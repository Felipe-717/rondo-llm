"""Count parameters for the current RondoLM and ReferenceGDN without allocating them."""

import argparse
import json
from pathlib import Path


def count_params(config):
    keys = ("vocab_size", "width", "n_heads", "loops", "bigram_buckets", "trigram_buckets", "memory_dim", "context_length")
    if any(type(config.get(key)) is not int or config[key] < 1 for key in keys):
        raise ValueError("all configuration dimensions must be positive integers")
    vocab, width, heads = (config[key] for key in keys[:3])
    if width % heads or (width // heads) % 2:
        raise ValueError("width must divide evenly into heads with even head width")

    memory_dim = config["memory_dim"]
    memory = ((config["bigram_buckets"] + config["trigram_buckets"]) * memory_dim
              + 2 * memory_dim * width + width + 1)
    ffn = 3 * width * (8 * width // 3)
    block_norms = 2 * width
    gdn = 4 * width * width + 2 * width * heads
    attention = 4 * width * width + 2 * (width // heads)
    return {
        "embeddings": vocab * width,
        "memory": memory,
        "backbone": 6 * (block_norms + ffn + gdn) + 2 * (block_norms + ffn + attention) + width,
        "head": 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    with args.config.open(encoding="utf-8") as file:
        config = json.load(file)
    counts = count_params(config)
    total = sum(counts.values())
    for name, count in counts.items():
        print(f"{name}: {count:,}")
    print(f"unique total: {total:,}")
    print(f"memory share: {counts['memory'] / total:.2%}")
    print(f"context length: {config['context_length']}")
    print(f"AdamW two FP32 states estimate: {total * 8:,} bytes ({total * 8 / 2**30:.2f} GiB)")


if __name__ == "__main__":
    main()
