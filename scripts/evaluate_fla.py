"""Evaluate a Rondo checkpoint on document-bound prepared windows."""

import argparse
import json
from contextlib import nullcontext
from itertools import islice
import math
import sys
from pathlib import Path

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rondo.data import TokenizedDataset
from rondo.inference import load_model_for_inference
import torch.nn.functional as F


def evaluate(model, dataset, context_length, device, max_windows=None, batch_windows=1):
    if batch_windows < 1 or (max_windows is not None and max_windows < 1):
        raise ValueError("window limits must be positive")
    total_loss = tokens = windows = 0
    iterator = iter(dataset.iter_windows(context_length))
    with torch.no_grad():
        while max_windows is None or windows < max_windows:
            size = batch_windows if max_windows is None else min(batch_windows, max_windows - windows)
            batch = list(islice(iterator, size))
            if not batch:
                break
            length = max(len(window["input_ids"]) for window, _ in batch)
            inputs = torch.zeros((len(batch), length), dtype=torch.long, device=device)
            targets = torch.full((len(batch), length), -100, dtype=torch.long, device=device)
            for index, (window, _) in enumerate(batch):
                count = len(window["target_ids"])
                inputs[index, :count] = torch.tensor(window["input_ids"], device=device)
                targets[index, :count] = torch.tensor(window["target_ids"], device=device)
                tokens += count
            autocast = torch.autocast("cuda", dtype=torch.bfloat16) if torch.device(device).type == "cuda" else nullcontext()
            with autocast:
                logits = model(inputs)
            total_loss += F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]),
                                          targets.reshape(-1), ignore_index=-100, reduction="sum").item()
            windows += len(batch)
    if not tokens:
        raise ValueError("split has no usable windows")
    loss = total_loss / tokens
    return {"loss": loss, "perplexity": math.exp(min(loss, 700)),
            "bits_per_token": loss / math.log(2), "tokens": tokens, "windows": windows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--split", default="validation", choices=("train", "validation"))
    parser.add_argument("--max-windows", type=int)
    parser.add_argument("--batch-windows", type=int, default=1)
    parser.add_argument("--output-json")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    model = load_model_for_inference(args.checkpoint, args.config, args.device)
    dataset = TokenizedDataset(Path(args.manifest).resolve().parent, args.split)
    result = evaluate(model, dataset, config["context_length"], args.device, args.max_windows, args.batch_windows)
    rendered = json.dumps(result, indent=2, allow_nan=False)
    print(rendered)
    if args.output_json:
        Path(args.output_json).write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
