"""Versioned, compatibility-checked checkpoints for production training."""

import json
import math
import os
import random
import tempfile
from collections.abc import Mapping
from pathlib import Path

import torch


CHECKPOINT_FORMAT_VERSION = 2
METADATA_VERSION = 1
_METADATA_FIELDS = {
    "metadata_version",
    "architecture_config",
    "tokenizer_revision",
    "hash_version",
    "fla_revision",
    "dependency_revisions",
    "dtype",
    "dataset_identity",
}
_CHECKPOINT_FIELDS = {
    "format_version", "metadata", "model", "optimizer", "optimizer_names",
    "device_type", "scheduler", "rng", "cursor"
}


def _optimizer_names(model, optimizer):
    names = {id(parameter): name for name, parameter in model.named_parameters()}
    try:
        return [[names[id(parameter)] for parameter in group["params"]]
                for group in optimizer.param_groups]
    except KeyError as error:
        raise ValueError("optimizer contains a parameter outside the model") from error


def _device_type(model):
    devices = {parameter.device.type for parameter in model.parameters()}
    if len(devices) != 1:
        raise ValueError("checkpoint requires a model on one device type")
    return devices.pop()


def _json_value(value, name):
    if value is None or type(value) in (bool, int):
        return value
    if isinstance(value, str):
        return str(value)
    if type(value) is float and math.isfinite(value):
        return value
    if isinstance(value, Mapping) and all(type(key) is str for key in value):
        return {key: _json_value(item, name) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item, name) for item in value]
    raise ValueError(f"{name} must contain only JSON-compatible values")


def _revision(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty revision string")
    return str(value)


def _validate_metadata(metadata):
    if not isinstance(metadata, Mapping):
        raise ValueError("metadata must be a mapping")
    missing = _METADATA_FIELDS - set(metadata)
    extra = set(metadata) - _METADATA_FIELDS
    if missing or extra:
        raise ValueError("invalid metadata fields")
    if type(metadata["metadata_version"]) is not int or metadata["metadata_version"] != METADATA_VERSION:
        raise ValueError("unsupported metadata version")

    architecture = _json_value(metadata["architecture_config"], "architecture_config")
    if not isinstance(architecture, dict) or not architecture:
        raise ValueError("architecture_config must be a non-empty mapping")
    dependencies = _json_value(metadata["dependency_revisions"], "dependency_revisions")
    if not isinstance(dependencies, dict) or not dependencies:
        raise ValueError("dependency_revisions must be a non-empty mapping")
    for name, revision in dependencies.items():
        _revision(revision, f"dependency_revisions[{name!r}]")
    hash_version = metadata["hash_version"]
    if isinstance(hash_version, str):
        hash_version = str(hash_version)
    if not ((type(hash_version) is int and hash_version >= 0) or (isinstance(hash_version, str) and hash_version.strip())):
        raise ValueError("hash_version must be a non-negative integer or non-empty string")
    dataset_identity = _json_value(metadata["dataset_identity"], "dataset_identity")
    if isinstance(dataset_identity, str):
        dataset_identity = str(dataset_identity)
    if not ((isinstance(dataset_identity, str) and dataset_identity.strip()) or
            (isinstance(dataset_identity, dict) and dataset_identity)):
        raise ValueError("dataset_identity must be a non-empty string or mapping")

    return {
        "metadata_version": METADATA_VERSION,
        "architecture_config": architecture,
        "tokenizer_revision": _revision(metadata["tokenizer_revision"], "tokenizer_revision"),
        "hash_version": hash_version,
        "fla_revision": _revision(metadata["fla_revision"], "fla_revision"),
        "dependency_revisions": dependencies,
        "dtype": _revision(metadata["dtype"], "dtype"),
        "dataset_identity": dataset_identity,
    }


def _safe_tree(value, name, active=None):
    if value is None or type(value) in (str, bool, int, float):
        return value
    if type(value) is torch.Tensor:
        return value
    if active is None:
        active = set()
    if isinstance(value, Mapping):
        if id(value) in active:
            raise ValueError(f"{name} cannot contain cyclic data")
        active.add(id(value))
        try:
            if any(type(key) not in (str, int) for key in value):
                raise ValueError(f"{name} contains an unsupported mapping key")
            return {key: _safe_tree(item, name, active) for key, item in value.items()}
        finally:
            active.remove(id(value))
    if isinstance(value, (list, tuple)):
        if id(value) in active:
            raise ValueError(f"{name} cannot contain cyclic data")
        active.add(id(value))
        try:
            items = [_safe_tree(item, name, active) for item in value]
            return tuple(items) if isinstance(value, tuple) else items
        finally:
            active.remove(id(value))
    raise ValueError(f"{name} contains unsupported checkpoint data: {type(value).__name__}")


def _model_state(model):
    state = _safe_tree(dict(model.state_dict()), "model state")
    if not isinstance(state, dict) or any(type(key) is not str for key in state):
        raise ValueError("model state must map string names to tensors")
    if any(type(value) is not torch.Tensor for value in state.values()):
        raise ValueError("model state must contain only tensors")
    return state


def _rng_state():
    return {
        "python": random.getstate(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def _validate_rng(rng):
    if not isinstance(rng, dict) or set(rng) != {"python", "torch_cpu", "torch_cuda"}:
        raise ValueError("invalid checkpoint RNG state")
    cpu_state = rng["torch_cpu"]
    if type(cpu_state) is not torch.Tensor or cpu_state.dtype != torch.uint8 or cpu_state.ndim != 1:
        raise ValueError("invalid CPU RNG state")
    cuda_states = rng["torch_cuda"]
    if not isinstance(cuda_states, list) or any(
        type(state) is not torch.Tensor or state.dtype != torch.uint8 or state.ndim != 1
        for state in cuda_states
    ):
        raise ValueError("invalid CUDA RNG state")
    try:
        random.Random().setstate(rng["python"])
        torch.Generator(device="cpu").set_state(cpu_state)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError("invalid checkpoint RNG state") from exc
    if cuda_states and torch.cuda.is_available() and len(cuda_states) != torch.cuda.device_count():
        raise ValueError("checkpoint CUDA device count does not match this runtime")
    if cuda_states and torch.cuda.is_available():
        try:
            for index, state in enumerate(cuda_states):
                torch.Generator(device=f"cuda:{index}").set_state(state)
        except (RuntimeError, TypeError, ValueError) as exc:
            raise ValueError("invalid CUDA RNG state") from exc


def _validate_model_compatibility(model, saved_state):
    if not isinstance(saved_state, dict):
        raise ValueError("invalid model state in checkpoint")
    current = model.state_dict()
    if set(saved_state) != set(current):
        raise ValueError("checkpoint model parameters do not match the model")
    for name, tensor in current.items():
        saved = saved_state[name]
        if type(tensor) is not torch.Tensor or type(saved) is not torch.Tensor:
            raise ValueError("model state must contain only tensors")
        if saved.shape != tensor.shape or saved.dtype != tensor.dtype:
            raise ValueError(f"checkpoint model tensor {name!r} has incompatible shape or dtype")


def _validate_optimizer_compatibility(optimizer, saved_state):
    if not isinstance(saved_state, dict) or set(saved_state) != {"state", "param_groups"}:
        raise ValueError("invalid optimizer state in checkpoint")
    saved_groups = saved_state["param_groups"]
    current_groups = optimizer.state_dict()["param_groups"]
    if not isinstance(saved_groups, list) or len(saved_groups) != len(current_groups):
        raise ValueError("checkpoint optimizer groups do not match the optimizer")
    param_ids = []
    for saved, current in zip(saved_groups, current_groups):
        if (not isinstance(saved, dict) or not isinstance(saved.get("params"), list)
                or len(saved["params"]) != len(current["params"])):
            raise ValueError("checkpoint optimizer parameters do not match the optimizer")
        param_ids.extend(saved["params"])
    if any(type(param_id) is not int for param_id in param_ids) or len(set(param_ids)) != len(param_ids):
        raise ValueError("invalid parameter identifiers in optimizer state")
    state = saved_state["state"]
    if not isinstance(state, dict) or any(key not in param_ids for key in state):
        raise ValueError("invalid parameter state in checkpoint optimizer")


def save_checkpoint(path, model, optimizer, *, metadata, cursor, scheduler=None):
    """Atomically save a safe checkpoint with required provenance and progress."""
    metadata = _validate_metadata(metadata)
    cursor = _safe_tree(cursor, "cursor")
    if not isinstance(cursor, dict) or not cursor:
        raise ValueError("cursor must be a non-empty mapping")
    optimizer_state = _safe_tree(optimizer.state_dict(), "optimizer state")
    scheduler_state = None if scheduler is None else _safe_tree(scheduler.state_dict(), "scheduler state")
    payload = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "metadata": metadata,
        "model": _model_state(model),
        "optimizer": optimizer_state,
        "optimizer_names": _optimizer_names(model, optimizer),
        "device_type": _device_type(model),
        "scheduler": scheduler_state,
        "rng": _safe_tree(_rng_state(), "RNG state"),
        "cursor": cursor,
    }

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, delete=False
        ) as checkpoint_file:
            temp_path = Path(checkpoint_file.name)
            torch.save(payload, checkpoint_file)
            checkpoint_file.flush()
            os.fsync(checkpoint_file.fileno())
        os.replace(temp_path, path)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def load_checkpoint(path, model, optimizer, *, expected_metadata, scheduler=None):
    """Validate compatibility before restoring state; return the saved cursor."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or set(checkpoint) != _CHECKPOINT_FIELDS:
        raise ValueError("incomplete or invalid training checkpoint")
    checkpoint = _safe_tree(checkpoint, "checkpoint")
    if (type(checkpoint["format_version"]) is not int
            or checkpoint["format_version"] != CHECKPOINT_FORMAT_VERSION):
        raise ValueError("unsupported checkpoint format version")

    saved_metadata = _validate_metadata(checkpoint["metadata"])
    wanted_metadata = _validate_metadata(expected_metadata)
    if json.dumps(saved_metadata, sort_keys=True) != json.dumps(wanted_metadata, sort_keys=True):
        raise ValueError("checkpoint metadata does not match the requested run")
    if checkpoint["optimizer_names"] != _optimizer_names(model, optimizer):
        raise ValueError("checkpoint optimizer parameter order does not match")
    if checkpoint["device_type"] != _device_type(model):
        raise ValueError("checkpoint model device type does not match")

    cursor = _safe_tree(checkpoint["cursor"], "cursor")
    if not isinstance(cursor, dict) or not cursor:
        raise ValueError("invalid checkpoint cursor")
    _validate_rng(checkpoint["rng"])
    _validate_model_compatibility(model, checkpoint["model"])
    _validate_optimizer_compatibility(optimizer, checkpoint["optimizer"])

    scheduler_state = checkpoint["scheduler"]
    if (scheduler is None) != (scheduler_state is None):
        raise ValueError("checkpoint scheduler does not match the requested run")
    if scheduler is not None:
        current_scheduler = scheduler.state_dict()
        if not isinstance(scheduler_state, dict) or set(scheduler_state) != set(current_scheduler):
            raise ValueError("checkpoint scheduler state does not match the scheduler")

    optimizer.load_state_dict(checkpoint["optimizer"])
    if scheduler is not None:
        scheduler.load_state_dict(scheduler_state)
    model.load_state_dict(checkpoint["model"], strict=True)
    torch.set_rng_state(checkpoint["rng"]["torch_cpu"])
    random.setstate(checkpoint["rng"]["python"])
    if checkpoint["rng"]["torch_cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(checkpoint["rng"]["torch_cuda"])
    return cursor
