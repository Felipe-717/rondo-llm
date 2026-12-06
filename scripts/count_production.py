"""Count unique trainable tensors in the configured FLA model on the meta device.

Run as: python -m scripts.count_production --config configs/rondo-200m.json
"""

import argparse
import importlib
import json
from pathlib import Path

import torch

from rondo.factory import build_production_model


def count_parameters(model):
    counts = {"embeddings": 0, "memory": 0, "backbone": 0, "head": 0}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            group = ("embeddings" if name.startswith("token_embedding.") else
                     "memory" if name.startswith("memory.") else
                     "head" if name.startswith("lm_head.") else "backbone")
            counts[group] += parameter.numel()
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    with args.config.open(encoding="utf-8") as file:
        config = json.load(file)
    importlib.import_module("fla.layers.gated_deltanet")
    with torch.device("meta"):
        model = build_production_model(config)
    counts = count_parameters(model)
    total = sum(counts.values())
    for name, count in counts.items():
        print(f"{name}: {count:,}")
    print(f"unique trainable total: {total:,}")
    print(f"memory share: {counts['memory'] / total:.2%}")
    print(f"context length: {config['context_length']}")
    print(f"AdamW two FP32 states estimate: {total * 8:,} bytes ({total * 8 / 2**30:.2f} GiB)")


if __name__ == "__main__":
    main()
