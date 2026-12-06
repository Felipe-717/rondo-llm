"""Run a bounded synthetic production smoke: python -m scripts.smoke_fla [--config JSON]."""

import argparse
import json
import tempfile
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from rondo.checkpoint import METADATA_VERSION, load_checkpoint, save_checkpoint
from rondo.factory import build_production_model
from rondo.fla_gdn import FLA_VERSION
from rondo.generation import generate
from rondo.memory import HASH_VERSION


TINY_CONFIG = dict(vocab_size=128, width=64, n_heads=4, loops=1, context_length=16,
                   bigram_buckets=128, trigram_buckets=128, memory_dim=16)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="JSON architecture, e.g. configs/rondo-200m.json")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="fp32")
    parser.add_argument("--sequence-length", type=int, help="training input length, up to config context_length")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; production FLA requires a working CUDA environment")
    if (args.device == "cuda" and args.precision == "bf16"
            and not torch.cuda.is_bf16_supported(including_emulation=False)):
        parser.error("BF16 precision requires native BF16 support on the selected CUDA GPU")
    if args.config:
        with args.config.open(encoding="utf-8") as file:
            config = json.load(file)
    else:
        config = TINY_CONFIG.copy()
    length = args.sequence_length if args.sequence_length is not None else min(config["context_length"], 16)
    if not 1 <= length <= config["context_length"]:
        parser.error(f"sequence length must be between 1 and config context_length ({config['context_length']})")

    torch.manual_seed(7)
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    model = build_production_model(config).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    def model_forward(model, tokens):
        with torch.autocast(device_type=args.device, dtype=torch.bfloat16,
                            enabled=args.precision == "bf16"):
            return model(tokens)

    metadata = {
        "metadata_version": METADATA_VERSION, "architecture_config": config,
        "tokenizer_revision": "synthetic-tokens", "hash_version": HASH_VERSION,
        "fla_revision": FLA_VERSION, "dependency_revisions": {"torch": str(torch.__version__)},
        "dtype": "bfloat16" if args.precision == "bf16" else "float32",
        "dataset_identity": "synthetic-random-tokens",
    }

    def step(model, optimizer):
        tokens = torch.randint(config["vocab_size"], (1, length + 1), device=args.device)
        optimizer.zero_grad(set_to_none=True)
        logits = model_forward(model, tokens[:, :-1])
        loss = F.cross_entropy(logits.float().reshape(-1, config["vocab_size"]), tokens[:, 1:].reshape(-1))
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite training loss")
        loss.backward()
        optimizer.step()
        return loss.item(), tokens

    with tempfile.TemporaryDirectory() as directory:
        checkpoint = Path(directory) / "smoke.pt"
        first, _ = step(model, optimizer)
        save_checkpoint(checkpoint, model, optimizer, metadata=metadata, cursor={"step": 1})
        expected_loss, expected_tokens = step(model, optimizer)
        with torch.no_grad():
            expected_logits = model_forward(model, expected_tokens[:, :-1])
        del model, optimizer
        model = build_production_model(config).to(args.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        cursor = load_checkpoint(checkpoint, model, optimizer, expected_metadata=metadata)
        if cursor != {"step": 1}:
            raise RuntimeError("unexpected checkpoint cursor")
        second, resumed_tokens = step(model, optimizer)
        with torch.no_grad():
            resumed_logits = model_forward(model, resumed_tokens[:, :-1])
        if not torch.equal(expected_tokens, resumed_tokens) or not torch.isclose(
            torch.tensor(expected_loss), torch.tensor(second), rtol=1e-4, atol=1e-5
        ) or not torch.allclose(expected_logits, resumed_logits, rtol=1e-4, atol=1e-5):
            raise RuntimeError("checkpoint continuation does not match uninterrupted training")
        model.eval()
        with torch.no_grad():
            tokens = torch.randint(config["vocab_size"], (1, length + 1), device=args.device)
            logits = model_forward(model, tokens[:, :-1])
            validation = F.cross_entropy(logits.float().reshape(-1, config["vocab_size"]), tokens[:, 1:].reshape(-1))
        if not torch.isfinite(logits).all() or not torch.isfinite(validation):
            raise RuntimeError("non-finite validation loss")
        prompt = tokens[:, :1]
        with torch.autocast(device_type=args.device, dtype=torch.bfloat16,
                            enabled=args.precision == "bf16"):
            generated = generate(model, prompt, 1)
        if generated.shape != (1, 2) or not torch.equal(generated[:, :1], prompt) or not (
            (generated >= 0) & (generated < config["vocab_size"])
        ).all():
            raise RuntimeError("invalid generated tokens")
        if args.device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        print(f"device={args.device} precision={args.precision} sequence_length={length} steps=2 "
              f"training_tokens={2 * length} reference_tokens={length} elapsed_seconds={elapsed:.2f}")
        print(f"train_loss_first={first:.4f} train_loss_resumed={second:.4f} validation_loss={validation.item():.4f}")
        print(f"peak_vram_bytes={torch.cuda.max_memory_allocated() if args.device == 'cuda' else 'n/a'}")
        print(f"generated_tokens={generated.tolist()}")
        print("checkpoint=save and resume passed (continuation tokens, loss and logits matched)")


if __name__ == "__main__":
    main()
