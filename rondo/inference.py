"""Load compatible model weights without restoring training state."""

import json
from pathlib import Path

import torch

from rondo.checkpoint import CHECKPOINT_FORMAT_VERSION
from rondo.data import TOKENIZER_NAME, TOKENIZER_REVISION
from rondo.factory import build_production_model


def load_model_for_inference(checkpoint_path, config_path, device):
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("metadata"), dict):
        raise ValueError("invalid checkpoint metadata")
    metadata = checkpoint["metadata"]
    if checkpoint.get("format") in ("rondo-sft-1", "rondo-dpo-1", "rondo-grpo-1"):
        architecture = metadata.get("config")
        expected_revision = TOKENIZER_REVISION
    elif checkpoint.get("format_version") == CHECKPOINT_FORMAT_VERSION:
        architecture = metadata.get("architecture_config", {}).get("model")
        expected_revision = f"{TOKENIZER_NAME}@{TOKENIZER_REVISION}"
    else:
        raise ValueError("unsupported checkpoint format")
    if architecture != config:
        raise ValueError("checkpoint architecture does not match config")
    if metadata.get("tokenizer_revision") != expected_revision:
        raise ValueError("checkpoint tokenizer revision does not match pinned tokenizer")
    if not isinstance(checkpoint.get("model"), dict):
        raise ValueError("checkpoint model weights are missing")
    model = build_production_model(config).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    return model
