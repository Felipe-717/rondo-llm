"""Train from one prepared manifest, or from a primary and a secondary manifest mixed by token ratio."""

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import random
import sys
import time
from collections import deque
from fractions import Fraction
from itertools import chain
from pathlib import Path

import torch
import torch.nn.functional as F

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rondo.checkpoint import METADATA_VERSION, load_checkpoint, save_checkpoint
from rondo.data import FORMAT_VERSION, TokenizedDataset
from rondo.depth import mixed_depths, validate_cycle
from rondo.factory import build_production_model
from rondo.fla_gdn import FLA_VERSION
from rondo.memory import HASH_VERSION
from rondo.mix import PRIMARY, SECONDARY, MixState, mix_samples
from rondo.optim import build_optimizer, build_wsd_scheduler
from rondo.progress import emit, progress_line


DEFAULT_GRAD_CLIP = 1.0
DEFAULT_SECONDARY_FRACTION = 0.05
MAX_MIX_DENOMINATOR = 10**6
PRECISIONS = ("bf16", "fp16")
# shortcut: fixed cap, not tuned on a GPU; after this many consecutive skipped fp16 steps the run stops, revisit with measured skip rates.
MAX_CONSECUTIVE_SKIPPED_STEPS = 16


def require_native_cuda_bf16():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; prepared production training has no CPU fallback")
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("training requires native CUDA BF16 support on the selected GPU")


def require_cuda_fp16():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; prepared production training has no CPU fallback")


def seed_everything(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _runtime_revisions():
    try:
        triton_version = importlib.metadata.version("triton")
    except importlib.metadata.PackageNotFoundError as exc:
        raise RuntimeError("Triton package metadata is required; backend version cannot be pinned") from exc
    triton_f32_default = os.environ.get("TRITON_F32_DEFAULT")
    if not triton_f32_default or not triton_f32_default.strip():
        raise RuntimeError("TRITON_F32_DEFAULT must be explicitly configured for training and resume")
    return {
        "torch": str(torch.__version__),
        "torch_cuda_build": str(torch.version.cuda) if torch.version.cuda else "cpu-only",
        "flash-linear-attention": FLA_VERSION,
        "triton": triton_version,
        "TRITON_F32_DEFAULT": triton_f32_default,
    }


def _read_config(path):
    path = Path(path)
    raw = path.read_bytes()
    try:
        config = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read JSON model config at {path}") from exc
    if not isinstance(config, dict):
        raise ValueError("model config must be a JSON object")
    return config, hashlib.sha256(raw).hexdigest()


def _training_parameters(
    total_steps, warmup_steps, decay_steps, min_lr_ratio, muon_lr,
    adamw_lr, muon_weight_decay, adamw_weight_decay, checkpoint_every, grad_clip, seed,
):
    if type(total_steps) is not int or total_steps < 1:
        raise ValueError("total_steps must be a positive integer")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    warmup_steps = total_steps // 10 if warmup_steps is None else warmup_steps
    decay_steps = max(1, total_steps // 10) if decay_steps is None else decay_steps
    if (type(warmup_steps) is not int or warmup_steps < 0
            or type(decay_steps) is not int or decay_steps < 1
            or warmup_steps + decay_steps > total_steps):
        raise ValueError("warmup_steps and decay_steps must fit within total_steps")
    if (type(checkpoint_every) is not int or checkpoint_every < 1):
        raise ValueError("checkpoint_every must be a positive integer")
    if (not math.isfinite(min_lr_ratio) or not 0 <= min_lr_ratio <= 1
            or not math.isfinite(grad_clip) or grad_clip <= 0
            or any(not math.isfinite(value) or value <= 0 for value in (muon_lr, adamw_lr))
            or any(not math.isfinite(value) or value < 0
                   for value in (muon_weight_decay, adamw_weight_decay))):
        raise ValueError("invalid optimizer or scheduler hyperparameters")
    return {
        "total_steps": total_steps,
        "warmup_steps": warmup_steps,
        "decay_steps": decay_steps,
        "min_lr_ratio": min_lr_ratio,
        "muon_lr": muon_lr,
        "adamw_lr": adamw_lr,
        "muon_weight_decay": muon_weight_decay,
        "adamw_weight_decay": adamw_weight_decay,
        "checkpoint_every": checkpoint_every,
        "grad_clip": grad_clip,
        "seed": seed,
        "split": "train",
    }


def _mixture_weights(secondary_manifest_path, secondary_fraction):
    """Return integer ``{PRIMARY: w, SECONDARY: w}`` token weights, or None for one source."""
    if secondary_manifest_path is None:
        if secondary_fraction is not None:
            raise ValueError("secondary_fraction requires a secondary manifest")
        return None
    fraction = DEFAULT_SECONDARY_FRACTION if secondary_fraction is None else secondary_fraction
    if type(fraction) not in (int, float) or not math.isfinite(fraction) or not 0 < fraction < 1:
        raise ValueError("secondary fraction must be a number strictly between 0 and 1")
    ratio = Fraction(str(fraction))
    if ratio.denominator > MAX_MIX_DENOMINATOR:
        raise ValueError("secondary fraction must have at most six decimal digits")
    return {PRIMARY: ratio.denominator - ratio.numerator, SECONDARY: ratio.numerator}


def compute_window_loss(model, window, device, autocast_dtype=torch.bfloat16):
    """Compute one unbatched, document-bound next-token loss."""
    inputs, targets = window["input_ids"], window["target_ids"]
    if not inputs or len(inputs) != len(targets):
        raise ValueError("training window must contain aligned non-empty input and target IDs")
    inputs = torch.tensor(inputs, dtype=torch.long, device=device).unsqueeze(0)
    targets = torch.tensor(targets, dtype=torch.long, device=device).unsqueeze(0)
    if torch.device(device).type == "cuda":
        with torch.autocast(device_type="cuda", dtype=autocast_dtype):
            logits = model(inputs)
    else:
        logits = model(inputs)
    if logits.ndim != 3 or logits.shape[:2] != targets.shape:
        raise ValueError("model must return [batch, time, vocabulary] logits for each input token")
    loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1))
    if not torch.isfinite(loss):
        raise RuntimeError("non-finite training loss")
    return loss


def _batch_loss_sum(model, windows, device, autocast_dtype, pad_to=None, loops=None):
    # pad_to fixes the sequence length so Triton kernels see one shape (measured ~1.4x tokens/s on an RTX 3050 vs per-batch lengths).
    if not windows or any(not w["input_ids"] or len(w["input_ids"]) != len(w["target_ids"]) for w in windows):
        raise ValueError("training windows must contain aligned non-empty input and target IDs")
    length = max(len(w["input_ids"]) for w in windows)
    if pad_to:
        length = max(length, pad_to)
    inputs = torch.tensor([w["input_ids"] + [0] * (length - len(w["input_ids"])) for w in windows], dtype=torch.long, device=device)
    targets = torch.tensor([w["target_ids"] + [-100] * (length - len(w["target_ids"])) for w in windows], dtype=torch.long, device=device)
    kwargs = {} if loops is None else {"loops": loops}
    if torch.device(device).type == "cuda":
        with torch.autocast(device_type="cuda", dtype=autocast_dtype):
            logits = model(inputs, **kwargs)
    else:
        logits = model(inputs, **kwargs)
    if logits.ndim != 3 or logits.shape[:2] != targets.shape:
        raise ValueError("model must return [batch, time, vocabulary] logits for each input token")
    return F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="sum")


def _trained_tokens_at_cursor(dataset, cursor):
    start = dataset.start_cursor()
    if (not isinstance(cursor, dict)
            or set(cursor) != {"manifest_sha256", "split", "doc", "offset"}
            or cursor["manifest_sha256"] != start["manifest_sha256"]
            or cursor["split"] != dataset.split
            or type(cursor["doc"]) is not int
            or type(cursor["offset"]) is not int
            or cursor["doc"] < 0 or cursor["offset"] < 0):
        raise ValueError("invalid data cursor in training checkpoint")

    # Resume validation currently recounts preceding documents; it is O(documents before cursor).
    trained = 0
    for index, (record, _) in enumerate(dataset.iter_documents()):
        if index == cursor["doc"]:
            if cursor["offset"]:
                document_length = len(record["input_ids"])
                if not 1 < cursor["offset"] < document_length:
                    raise ValueError("invalid in-document offset in training checkpoint")
                trained += cursor["offset"] - 1
            return trained
        trained += len(record["input_ids"]) - 1
    if cursor["doc"] == dataset.document_count and cursor["offset"] == 0:
        return trained
    raise ValueError("data cursor is outside the prepared training split")


def _validate_mix_progress(state, datasets, trained_tokens):
    """Check mixer token counts against the saved per-source data cursors."""
    total = 0
    for source, dataset in datasets.items():
        cursor = state.cursors[source]
        expected = _trained_tokens_at_cursor(dataset, dataset.start_cursor() if cursor is None else cursor)
        if state.tokens[source] != expected:
            raise ValueError("mix token counts do not match the data cursors in training checkpoint")
        total += expected
    if total != trained_tokens:
        raise ValueError("checkpoint trained token count does not match its data cursors")


def _checkpoint_cursor(step, progress, trained_tokens, mixed):
    if mixed:
        return {"step": step, "mix_state": progress, "trained_tokens": trained_tokens}
    return {"step": step, "data_cursor": progress, "trained_tokens": trained_tokens}


class _ScheduleCheckpoint:
    """Checkpoint view of the LR schedule plus fp16 loss-scaler state, stored in the scheduler slot."""

    def __init__(self, scheduler, scaler):
        self.scheduler = scheduler
        self.scaler = scaler
        self.skipped_steps = 0

    def state_dict(self):
        return {
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "skipped_steps": self.skipped_steps,
        }

    def load_state_dict(self, state):
        if (not isinstance(state, dict) or set(state) != {"scheduler", "scaler", "skipped_steps"}
                or type(state["skipped_steps"]) is not int or state["skipped_steps"] < 0):
            raise ValueError("invalid fp16 scheduler or loss-scaler state in training checkpoint")
        self.scheduler.load_state_dict(state["scheduler"])
        self.scaler.load_state_dict(state["scaler"])
        self.skipped_steps = state["skipped_steps"]


def _metadata(config, config_sha256, dataset, parameters, device, mixture=None, precision="bf16"):
    tokenizer = dataset.manifest["tokenizer"]
    tokenizer_sha256 = hashlib.sha256(json.dumps(
        tokenizer, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")).hexdigest()
    architecture = {"model": config, "config_sha256": config_sha256, "training": parameters}
    if mixture is not None:
        architecture["mixture"] = mixture
    return {
        "metadata_version": METADATA_VERSION,
        "architecture_config": architecture,
        "tokenizer_revision": f"{tokenizer['name']}@{tokenizer['revision']}",
        "hash_version": HASH_VERSION if config.get("ngram_memory", True) else 0,
        "fla_revision": FLA_VERSION,
        "dependency_revisions": _runtime_revisions(),
        "dtype": "float16" if precision == "fp16" else ("bfloat16" if device.type == "cuda" else "float32"),
        "dataset_identity": {
            "manifest_sha256": dataset.start_cursor()["manifest_sha256"],
            "tokenizer_sha256": tokenizer_sha256,
            "format_version": FORMAT_VERSION,
            "split": dataset.split,
        },
    }


def train_prepared(
    config_path,
    manifest_path,
    checkpoint_path,
    *,
    total_steps=1000,
    warmup_steps=None,
    decay_steps=None,
    min_lr_ratio=0.1,
    muon_lr=0.02,
    adamw_lr=3e-4,
    muon_weight_decay=0.1,
    adamw_weight_decay=0.01,
    checkpoint_every=100,
    grad_clip=DEFAULT_GRAD_CLIP,
    seed=0,
    max_run_steps=None,
    resume=False,
    device="cuda",
    model_factory=None,
    optimizer_factory=None,
    secondary_manifest_path=None,
    secondary_fraction=None,
    mix_sources=None,
    precision="bf16",
    scaler_factory=None,
    accum_steps=1, log_file=None, log_every=10, eval_every=0, eval_windows=50,
    micro_batch=1, no_tf32=False, compile_model=False, mixed_depth_steps=0, depth_cycle=None,
):
    """Train sequentially on a prepared train split, optionally mixed with a secondary split, and save resumably.

    With ``secondary_manifest_path`` the trainer draws windows from both splits at the
    token ratio ``secondary_fraction`` (default 0.05) via ``rondo.mix``; the mix stops
    when either source is exhausted. ``mix_sources`` (``{name: (manifest.json, weight)}``,
    three or more, the first being ``manifest_path``) mixes N named sources the same way.

    If mixed_depth_steps is positive, train at depth one first, then rotate
    depths 1..K (or depth_cycle) across microbatches for the final N optimizer
    updates. The schedule depends only on the saved step and microbatch index.

    ``precision="fp16"`` runs CUDA autocast in float16 with a GradScaler. The scaler
    unscales before clipping; a step with non-finite gradients is skipped without
    advancing the scheduler, the token count, or the data cursor, and the same window
    is retried with the reduced loss scale. Skipped steps are counted in the result.
    ``scaler_factory`` overrides the default ``torch.amp.GradScaler("cuda")`` for tests.
    """
    if any(type(x) is not int or x < 1 for x in (accum_steps, micro_batch, log_every, eval_windows)) or type(eval_every) is not int or eval_every < 0:
        raise ValueError("invalid accumulation, logging, or evaluation interval")
    if type(no_tf32) is not bool or type(compile_model) is not bool:
        raise ValueError("no_tf32 and compile_model must be booleans")
    if eval_every and log_file is None:
        raise ValueError("evaluation requires --log-file")
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of: {', '.join(PRECISIONS)}")
    if precision == "bf16" and scaler_factory is not None:
        raise ValueError("scaler_factory requires precision fp16")
    checkpoint_path = Path(checkpoint_path)
    if checkpoint_path.exists() and not resume:
        raise FileExistsError(f"refusing to overwrite checkpoint without --resume: {checkpoint_path}")
    if resume and not checkpoint_path.is_file():
        raise FileNotFoundError(f"cannot resume; checkpoint does not exist: {checkpoint_path}")
    if optimizer_factory is None and not callable(getattr(torch.optim, "Muon", None)):
        raise RuntimeError("native torch.optim.Muon is unavailable; No AdamW fallback is used")
    if max_run_steps is not None and (type(max_run_steps) is not int or max_run_steps < 1):
        raise ValueError("max_run_steps must be a positive integer when provided")

    parameters = _training_parameters(
        total_steps, warmup_steps, decay_steps, min_lr_ratio, muon_lr,
        adamw_lr, muon_weight_decay, adamw_weight_decay, checkpoint_every, grad_clip, seed,
    )
    if accum_steps != 1:
        parameters["accum_steps"] = accum_steps
    if micro_batch != 1:
        parameters["micro_batch"] = micro_batch
    if mix_sources is not None:
        if secondary_manifest_path is not None or secondary_fraction is not None:
            raise ValueError("use either mix_sources or a secondary manifest, not both")
        if not isinstance(mix_sources, dict) or len(mix_sources) < 3:
            raise ValueError("mix_sources needs three or more named sources; use a secondary manifest for two")
        weights = {name: weight for name, (_, weight) in mix_sources.items()}
        MixState(weights=weights)  # validates the weights
        if Path(next(iter(mix_sources.values()))[0]).resolve() != Path(manifest_path).resolve():
            raise ValueError("the first mix source must be the primary manifest")
    else:
        weights = _mixture_weights(secondary_manifest_path, secondary_fraction)
    mixed = weights is not None
    config, config_sha256 = _read_config(config_path)
    if type(mixed_depth_steps) is not int or not 0 <= mixed_depth_steps <= total_steps:
        raise ValueError("mixed_depth_steps must be between zero and total_steps")
    if depth_cycle is not None:
        if not mixed_depth_steps:
            raise ValueError("depth cycle requires a mixed phase")
        validate_cycle(depth_cycle, config.get("loops", 1))
        parameters["depth_cycle"] = list(depth_cycle)
    if mixed_depth_steps:
        if config.get("loops", 1) < 2 or (depth_cycle is None and accum_steps < config["loops"]):
            raise ValueError("mixed depth needs at least two loops and accum_steps >= loops")
        parameters["mixed_depth_steps"] = mixed_depth_steps
    switch_step = total_steps - mixed_depth_steps
    manifest_path = Path(manifest_path).resolve()
    if manifest_path.name != "manifest.json":
        raise ValueError("--manifest must point to the prepared dataset's manifest.json")
    dataset = TokenizedDataset(manifest_path.parent, "train")
    validation = TokenizedDataset(manifest_path.parent, "validation") if eval_every else None
    if validation is not None and not next(validation.iter_windows(config["context_length"]), None):
        raise ValueError("validation split has no usable windows")
    secondary = None
    mixture = None
    if mix_sources is not None:
        names = list(mix_sources)
        datasets = {names[0]: dataset}
        for name in names[1:]:
            path = Path(mix_sources[name][0]).resolve()
            if path.name != "manifest.json":
                raise ValueError(f"mix source {name} must point to a prepared dataset's manifest.json")
            datasets[name] = TokenizedDataset(path.parent, "train")
            if datasets[name].manifest["tokenizer"] != dataset.manifest["tokenizer"]:
                raise ValueError("all mix sources must use the primary manifest tokenizer")
        hashes = {name: ds.start_cursor()["manifest_sha256"] for name, ds in datasets.items()}
        if len(set(hashes.values())) != len(hashes):
            raise ValueError("mix source manifests must differ")
        mixture = {"manifest_sha256": hashes, "weights": dict(weights)}
    elif mixed:
        secondary_path = Path(secondary_manifest_path).resolve()
        if secondary_path.name != "manifest.json":
            raise ValueError("--secondary-manifest must point to a prepared dataset's manifest.json")
        secondary = TokenizedDataset(secondary_path.parent, "train")
        if secondary.start_cursor()["manifest_sha256"] == dataset.start_cursor()["manifest_sha256"]:
            raise ValueError("secondary manifest must differ from the primary manifest")
        if secondary.manifest["tokenizer"] != dataset.manifest["tokenizer"]:
            raise ValueError("secondary manifest tokenizer must match the primary manifest tokenizer")
        mixture = {
            "secondary_manifest_sha256": secondary.start_cursor()["manifest_sha256"],
            "weights": dict(weights),
        }
        datasets = {PRIMARY: dataset, SECONDARY: secondary}
    if precision == "fp16":
        # Recorded in metadata so resuming with another precision fails the metadata check.
        parameters["precision"] = precision
    device = torch.device(device)
    if device.type == "cuda" and not no_tf32:
        torch.set_float32_matmul_precision("high")
    metadata = _metadata(config, config_sha256, dataset, parameters, device, mixture, precision)

    model_factory = build_production_model if model_factory is None else model_factory
    optimizer_factory = build_optimizer if optimizer_factory is None else optimizer_factory
    seed_everything(seed)
    model = model_factory(config).to(device)
    optimizer = optimizer_factory(
        model,
        muon_lr=muon_lr,
        adamw_lr=adamw_lr,
        muon_weight_decay=muon_weight_decay,
        adamw_weight_decay=adamw_weight_decay,
    )
    scheduler = build_wsd_scheduler(
        optimizer,
        total_steps=total_steps,
        warmup_steps=parameters["warmup_steps"],
        decay_steps=parameters["decay_steps"],
        min_lr_ratio=min_lr_ratio,
    )
    scaler = None
    if precision == "fp16":
        scaler = torch.amp.GradScaler("cuda") if scaler_factory is None else scaler_factory()
    checkpoint_scheduler = scheduler if scaler is None else _ScheduleCheckpoint(scheduler, scaler)
    autocast_dtype = torch.float16 if precision == "fp16" else torch.bfloat16

    if resume:
        saved = load_checkpoint(
            checkpoint_path, model, optimizer, scheduler=checkpoint_scheduler,
            expected_metadata=metadata,
        )
        expected_keys = {"step", "mix_state", "trained_tokens"} if mixed else {"step", "data_cursor", "trained_tokens"}
        if (set(saved) != expected_keys
                or type(saved["step"]) is not int
                or not 0 <= saved["step"] <= total_steps):
            raise ValueError("invalid step, data cursor, or token count in training checkpoint")
        if type(saved["trained_tokens"]) is not int or saved["trained_tokens"] < 0:
            raise ValueError("invalid trained token count in training checkpoint")
        step, trained_tokens = saved["step"], saved["trained_tokens"]
        if mixed:
            mix_state = MixState.from_dict(saved["mix_state"])
            if mix_state.weights != weights:
                raise ValueError("checkpoint mix weights do not match the requested mixture")
            progress = mix_state.to_dict()
        else:
            progress = saved["data_cursor"]
    else:
        step, trained_tokens = 0, 0
        mix_state = MixState(weights=dict(weights)) if mixed else None
        progress = mix_state.to_dict() if mixed else dataset.start_cursor()

    # FLA Triton kernels may cause graph breaks; compile performance has not been measured.
    forward_model = model
    if compile_model:
        try:
            forward_model = torch.compile(model)
        except Exception as exc:
            raise RuntimeError(f"torch.compile failed: {exc}") from exc

    context_length = config["context_length"]
    pad_to = context_length if torch.device(device).type == "cuda" else None
    if mixed:
        if resume:
            _validate_mix_progress(mix_state, datasets, trained_tokens)
        queued = {name: deque() for name in datasets}

        def source_samples(source, source_dataset, start):
            # mix_samples yields each source's samples in order, so the FIFO matches each yielded sample.
            for window, next_cursor in source_dataset.iter_windows(context_length, cursor=start):
                queued[source].append(window)
                yield source, window["target_ids"], next_cursor

        samples = mix_samples(
            {name: source_samples(name, ds, mix_state.cursors[name]) for name, ds in datasets.items()},
            state=mix_state,
        )

        def mixed_windows():
            for source, _, _ in samples:
                yield queued[source].popleft(), mix_state.to_dict()

        iterator = mixed_windows()
    else:
        iterator = iter(dataset.iter_windows(context_length, cursor=progress))
    try:
        first_window = next(iterator)
        iterator = chain((first_window,), iterator)
    except StopIteration:
        first_window = None

    if resume and not mixed and _trained_tokens_at_cursor(dataset, progress) != trained_tokens:
        raise ValueError("checkpoint trained token count does not match its data cursor")

    exhausted_reason = "source_exhausted" if mixed else "dataset_exhausted"
    last_loss = None
    run_start_step = step
    stop_reason = exhausted_reason if first_window is None else None
    last_saved_step = step if resume else None

    def save_progress():
        nonlocal last_saved_step, saved_seconds, log_time
        save_start = time.monotonic()
        save_checkpoint(
            checkpoint_path, model, optimizer, scheduler=checkpoint_scheduler,
            metadata=metadata,
            cursor=_checkpoint_cursor(step, progress, trained_tokens, mixed),
        )
        last_saved_step = step
        duration = time.monotonic() - save_start
        saved_seconds += duration
        log_time += duration

    start_time = time.monotonic()
    saved_seconds = 0.0
    log_time = start_time
    log_tokens = trained_tokens
    logged = set()
    previous_elapsed = 0.0
    if log_file is not None and Path(log_file).exists():
        with Path(log_file).open(encoding="utf-8") as existing:
            for line in existing:
                if line.strip():
                    record = json.loads(line)
                    logged.add((record.get("type"), record.get("step")))
                    if resume and record.get("type") == "train" and record.get("step") <= step:
                        previous_elapsed = record.get("elapsed_s", 0.0)

    def write_log(record):
        if log_file is None or (record["type"], record["step"]) in logged:
            return
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        with Path(log_file).open("a", encoding="utf-8") as output:
            output.write(json.dumps(record, allow_nan=False) + "\n")
            output.flush()
        logged.add((record["type"], record["step"]))

    def evaluate():
        if ("val", step) in logged:
            return
        was_training = model.training
        cpu_rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
        python_rng = random.getstate()
        total_loss = torch.zeros((), device=device)
        total_tokens = 0
        eval_depth = 1 if mixed_depth_steps and step <= switch_step else None
        model.eval()
        try:
            with torch.no_grad():
                batch = []
                for index, (window, _) in enumerate(validation.iter_windows(context_length)):
                    if index >= eval_windows:
                        break
                    batch.append(window)
                    total_tokens += len(window["target_ids"])
                    if len(batch) == micro_batch:
                        total_loss += _batch_loss_sum(forward_model, batch, device, autocast_dtype, pad_to, eval_depth)
                        batch = []
                if batch:
                    total_loss += _batch_loss_sum(forward_model, batch, device, autocast_dtype, pad_to, eval_depth)
        finally:
            torch.set_rng_state(cpu_rng)
            if cuda_rng:
                torch.cuda.set_rng_state_all(cuda_rng)
            random.setstate(python_rng)
            model.train(was_training)
        mean = (total_loss / total_tokens).item()
        if not math.isfinite(mean):
            raise RuntimeError("non-finite evaluation loss")
        write_log({"type": "val", "step": step, "val_loss": mean,
                   "loops": eval_depth or config.get("loops"),
                   "val_tokens": total_tokens, "val_ppl": math.exp(min(mean, 700))})

    def log_train(norm):
        nonlocal log_time, log_tokens
        if ("train", step) in logged:
            return
        loss_value = last_loss.item()
        if not math.isfinite(loss_value):
            raise RuntimeError("non-finite training loss")
        now = time.monotonic()
        elapsed_window = max(now - log_time, 1e-9)
        rates = [group["lr"] for group in optimizer.param_groups]
        write_log({"type": "train", "step": step, "loss": loss_value,
                   "muon_lr": rates[0], "adamw_lr": rates[-1], "grad_norm": float(norm),
                   "trained_tokens": trained_tokens, "tokens_per_sec": (trained_tokens - log_tokens) / elapsed_window,
                   "micro_batch": micro_batch, "windows_per_step": micro_batch * accum_steps,
                   "microbatch_loops": depths,
                   "valid_tokens_per_step": group_tokens,
                   "elapsed_s": previous_elapsed + now - start_time - saved_seconds,
                   "skipped_steps": checkpoint_scheduler.skipped_steps if scaler is not None else 0,
                   "peak_mem_gb": torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else 0.0})
        emit(progress_line("train", step, total_steps, now - start_time - saved_seconds,
                           f"loss {loss_value:.4f} | {(trained_tokens - log_tokens) / elapsed_window:,.0f} tok/s | "
                           f"gnorm {float(norm):.2f} | {trained_tokens:,} tokens | skipped {checkpoint_scheduler.skipped_steps if scaler is not None else 0}",
                           start=run_start_step))
        log_time, log_tokens = now, trained_tokens

    model.train()
    # A window whose fp16 step was skipped stays pending and is retried; it is never dropped,
    # so the saved data cursor always matches trained_tokens. It is None at every loop exit.
    pending = None
    consecutive_skips = 0
    while step < total_steps and stop_reason is None:
        if max_run_steps is not None and step - run_start_step >= max_run_steps:
            stop_reason = "run_cap"
            break
        if pending is None:
            pending = []
            try:
                for _ in range(accum_steps * micro_batch):
                    pending.append(next(iterator))
            except StopIteration:
                pending = None
                stop_reason = exhausted_reason
                break
        optimizer.zero_grad(set_to_none=True)
        group_tokens = sum(len(window["target_ids"]) for window, _ in pending)
        loss_sum = torch.zeros((), device=device)
        depths = (mixed_depths(step - switch_step, accum_steps, config["loops"], depth_cycle)
                  if mixed_depth_steps else [config.get("loops")] * accum_steps)
        for start in range(0, len(pending), micro_batch):
            windows = [window for window, _ in pending[start:start + micro_batch]]
            depth = depths[start // micro_batch] if mixed_depth_steps else None
            try:
                loss = _batch_loss_sum(forward_model, windows, device, autocast_dtype, pad_to, depth)
            except Exception as exc:
                if compile_model:
                    raise RuntimeError(f"compiled model forward failed: {exc}") from exc
                raise
            loss_sum += loss.detach()
            scaled_loss = loss / group_tokens
            try:
                if scaler is None:
                    scaled_loss.backward()
                else:
                    scaler.scale(scaled_loss).backward()
            except Exception as exc:
                if compile_model:
                    raise RuntimeError(f"compiled model backward failed: {exc}") from exc
                raise
        torch._assert_async(torch.isfinite(loss_sum), "non-finite training loss")
        if scaler is not None:
            scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), grad_clip, error_if_nonfinite=scaler is None,
        )
        if scaler is not None and not torch.isfinite(grad_norm):
            scaler.update()
            checkpoint_scheduler.skipped_steps += 1
            consecutive_skips += 1
            if consecutive_skips > MAX_CONSECUTIVE_SKIPPED_STEPS:
                raise RuntimeError(
                    f"fp16 training skipped {consecutive_skips} consecutive steps for non-finite "
                    f"gradients; stopping at step {step}, checkpoint {checkpoint_path} not updated"
                )
            continue
        if scaler is None:
            optimizer.step()
        else:
            scaler.step(optimizer)
            scaler.update()
        consecutive_skips = 0
        scheduler.step()
        step += 1
        progress = pending[-1][1]
        trained_tokens += group_tokens
        pending = None
        last_loss = loss_sum / group_tokens
        if log_file is not None and step % log_every == 0:
            log_train(grad_norm)
        if eval_every and step % eval_every == 0:
            evaluate()
        if step % checkpoint_every == 0:
            save_progress()

    if stop_reason in (None, "run_cap"):
        try:
            next(iterator)
        except StopIteration:
            stop_reason = exhausted_reason
        else:
            stop_reason = "planned_steps" if step == total_steps else "run_cap"

    if step > run_start_step:
        if log_file is not None:
            log_train(grad_norm)
        if eval_every:
            evaluate()
    if last_saved_step != step:
        save_progress()
    result = {
        "step": step,
        "steps_this_run": step - run_start_step,
        "cursor": progress,
        "trained_tokens": trained_tokens,
        "last_loss": last_loss.item() if last_loss is not None else None,
        "stop_reason": stop_reason,
        "precision": precision,
        "skipped_steps": checkpoint_scheduler.skipped_steps if scaler is not None else 0,
    }
    if mixed:
        # After exhaustion the mixer yields nothing more, so the live state is final and carries the
        # exhausted flags. Otherwise report the snapshot for the last trained step, since the
        # lookahead above may have advanced mix_state.
        final = mix_state if stop_reason == exhausted_reason and accum_steps * micro_batch == 1 else MixState.from_dict(progress)
        result["mix"] = final.report()
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="pinned model architecture JSON")
    parser.add_argument("--manifest", type=Path, required=True, help="primary prepared dataset manifest.json")
    parser.add_argument(
        "--secondary-manifest", type=Path,
        help="optional secondary prepared manifest.json mixed in at --secondary-fraction of training tokens",
    )
    parser.add_argument(
        "--secondary-fraction", type=float,
        help=f"secondary share of training tokens, strictly between 0 and 1 (default {DEFAULT_SECONDARY_FRACTION}); needs --secondary-manifest",
    )
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/train-prepared.pt"))
    parser.add_argument("--resume", action="store_true", help="continue the checkpoint at --checkpoint")
    parser.add_argument("--steps", type=int, default=1000, help="total optimizer steps, not additional steps")
    parser.add_argument("--seed", type=int, default=0, help="initial Python, torch, and CUDA RNG seed")
    parser.add_argument(
        "--max-run-steps", type=int,
        help="optional optimizer-step cap for this invocation; resume with the same --steps horizon",
    )
    parser.add_argument("--warmup-steps", type=int)
    parser.add_argument("--decay-steps", type=int)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--muon-lr", type=float, default=0.02)
    parser.add_argument("--adamw-lr", type=float, default=3e-4)
    parser.add_argument("--muon-weight-decay", type=float, default=0.1)
    parser.add_argument("--adamw-weight-decay", type=float, default=0.01)
    parser.add_argument("--checkpoint-every", type=int, default=100)
    parser.add_argument(
        "--grad-clip", type=float, default=DEFAULT_GRAD_CLIP,
        help="maximum global gradient norm before each optimizer update",
    )
    parser.add_argument(
        "--precision", choices=PRECISIONS, default="bf16",
        help="bf16 (default) needs native CUDA BF16; fp16 uses CUDA float16 autocast with GradScaler and "
             "skips non-finite steps, for GPUs without BF16 such as the Colab T4",
    )
    parser.add_argument("--accum-steps", type=int, default=1)
    parser.add_argument("--mixed-depth-steps", type=int, default=0,
                        help="final updates mixing 1..K loops within each step, after a depth-one phase (0 = fixed K)")
    parser.add_argument("--depth-cycle", type=int, nargs="+", help="custom microbatch depths during the mixed phase")
    parser.add_argument("--micro-batch", type=int, default=1)
    parser.add_argument("--no-tf32", action="store_true", help="disable enabling high float32 matmul precision")
    parser.add_argument("--compile", action="store_true", help="compile forward/backward; FLA Triton graph breaks and speed are unmeasured")
    parser.add_argument("--log-file", type=Path)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--eval-every", type=int, default=0)
    parser.add_argument("--eval-windows", type=int, default=50)
    args = parser.parse_args(argv)
    try:
        if args.precision == "bf16":
            require_native_cuda_bf16()
        else:
            require_cuda_fp16()
        result = train_prepared(
            args.config, args.manifest, args.checkpoint,
            total_steps=args.steps,
            warmup_steps=args.warmup_steps,
            decay_steps=args.decay_steps,
            min_lr_ratio=args.min_lr_ratio,
            muon_lr=args.muon_lr,
            adamw_lr=args.adamw_lr,
            muon_weight_decay=args.muon_weight_decay,
            adamw_weight_decay=args.adamw_weight_decay,
            checkpoint_every=args.checkpoint_every,
            grad_clip=args.grad_clip,
            seed=args.seed,
            max_run_steps=args.max_run_steps,
            resume=args.resume,
            device="cuda",
            secondary_manifest_path=args.secondary_manifest,
            secondary_fraction=args.secondary_fraction,
            precision=args.precision,
            accum_steps=args.accum_steps, log_file=args.log_file, log_every=args.log_every,
            eval_every=args.eval_every, eval_windows=args.eval_windows,
            micro_batch=args.micro_batch, no_tf32=args.no_tf32, compile_model=args.compile,
            mixed_depth_steps=args.mixed_depth_steps, depth_cycle=args.depth_cycle,
        )
    except (FileExistsError, FileNotFoundError, ImportError, OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    print(
        f"stop_reason={result['stop_reason']} step={result['step']}/{args.steps} "
        f"run_steps={result['steps_this_run']} trained_tokens={result['trained_tokens']} "
        f"last_loss={result['last_loss']} checkpoint={args.checkpoint}"
    )
    if args.precision == "fp16":
        print(f"precision=fp16 skipped_steps={result['skipped_steps']}")
    if "mix" in result:
        print(f"mix tokens={result['mix']['tokens']} actual_percent={result['mix']['actual_percent']} "
              f"within_bound={result['mix']['within_bound']}")
        print("data sources: primary and secondary prepared manifests mixed by token ratio")
    else:
        print("data sources: one prepared manifest")


if __name__ == "__main__":
    main()
