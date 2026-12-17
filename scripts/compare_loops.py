"""Compare depths of ONE checkpoint on the same documents. No training or downloads."""

import argparse
from collections import defaultdict
from contextlib import nullcontext
from itertools import islice
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from rondo.data import TOKENIZER_NAME, TOKENIZER_REVISION, TokenizedDataset, load_local_tokenizer
from rondo.inference import load_model_for_inference


def evaluation_windows(path, context_length, limit=None):
    """Read prepared validation windows or independent CoNLL-U sentences."""
    if path.suffix == ".conllu":
        tokenizer = load_local_tokenizer()
        prefix = tokenizer.encode("\n", add_special_tokens=False)
        if len(prefix) != 1:
            raise ValueError("expected a single-token newline")
        with path.open(encoding="utf-8") as handle:
            sentences = (line.rstrip("\r\n")[9:] for line in handle if line.startswith("# text = "))
            for index, text in enumerate(islice(sentences, limit)):
                ids = tokenizer.encode(text, add_special_tokens=False)
                if not 0 < len(ids) <= context_length:
                    raise ValueError(f"sentence {index} does not fit the context")
                yield dict(input_ids=prefix + ids[:-1], target_ids=ids, document_hash=index,
                           n_bytes=len(text.encode("utf-8")))
    else:
        if path.name != "manifest.json":
            raise ValueError("input must be manifest.json or a .conllu file")
        dataset = TokenizedDataset(path.parent, "validation")
        tokenizer = dataset.manifest["tokenizer"]
        if (tokenizer["name"], tokenizer["revision"]) != (TOKENIZER_NAME, TOKENIZER_REVISION):
            raise ValueError("validation tokenizer differs from the checkpoint tokenizer")
        for window, _ in islice(dataset.iter_windows(context_length), limit):
            yield window


def paired_interval(delta, counts, seed=0, draws=2000):
    """Paired bootstrap by document, preserving token weighting within each draw."""
    rng = np.random.default_rng(seed)
    estimates = []
    for start in range(0, draws, 64):
        idx = rng.integers(len(counts), size=(min(draws - start, 64), len(counts)))
        estimates.extend(delta[idx].sum(axis=1) / counts[idx].sum(axis=1))
    return np.quantile(estimates, [0.025, 0.975]).tolist()


@torch.no_grad()
def score(model, windows, budget, batch_size, device):
    """Return summed NLL and target counts in document order."""
    totals = defaultdict(lambda: [0.0, 0])
    cuda = torch.device(device).type == "cuda"
    start = None
    timed_tokens = 0
    iterator = iter(windows)
    while batch := list(islice(iterator, batch_size)):
        length = max(len(w["target_ids"]) for w in batch)
        if cuda:
            length = math.ceil(length / 128) * 128
        inputs = torch.tensor([w["input_ids"] + [0] * (length - len(w["input_ids"]))
                               for w in batch], device=device)
        targets = torch.tensor([w["target_ids"] + [-100] * (length - len(w["target_ids"]))
                                for w in batch], device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16) if cuda else nullcontext():
            logits = model(inputs, loops=budget)
        losses = F.cross_entropy(logits.float().flatten(0, 1), targets.flatten(),
                                 reduction="none").view_as(targets).sum(1).tolist()
        del logits
        for window, loss in zip(batch, losses):
            values = totals[window["document_hash"]]
            values[0] += loss
            values[1] += len(window["target_ids"])
            if start is not None:
                timed_tokens += len(window["target_ids"])
        if start is None:
            start = time.monotonic()  # exclude the first batch (kernel compilation)
    if not totals:
        raise ValueError("no input windows")
    elapsed = time.monotonic() - start
    losses, counts = np.asarray(list(totals.values())).T
    if not np.isfinite(losses).all() or (counts <= 0).any():
        raise ValueError("invalid evaluation loss or token count")
    return losses, counts, timed_tokens / elapsed if timed_tokens and elapsed else None


def compare(model, windows, budgets, batch_size, device, ablate_memory=False, ablate_balance=False):
    if not budgets or len(set(budgets)) != len(budgets) or batch_size <= 0:
        raise ValueError("provide distinct loop counts and a positive batch size")
    if ablate_memory and model.memory is None:
        raise ValueError("checkpoint has no n-gram memory")
    balance = getattr(model, "loop_balance", None)
    if ablate_balance and balance is None:
        raise ValueError("checkpoint has no loop balance")
    reference = model.loops
    original = model.memory.enabled if model.memory is not None else None
    variants = [(k, None) for k in dict.fromkeys([reference, *budgets])]
    if ablate_memory:
        variants.append((reference, "memory"))
    if ablate_balance:
        variants.append((reference, "balance"))
    results = []
    n_bytes = sum(w.get("n_bytes", 0) for w in windows)
    try:
        for budget, disable in variants:
            if model.memory is not None:
                model.memory.enabled = False if disable == "memory" else original
            if disable == "balance":
                model.loop_balance = None
            losses, counts, rate = score(model, windows, budget, batch_size, device)
            if not results:
                baseline = losses
            mean = float(losses.sum() / counts.sum())
            delta = losses - baseline
            row = dict(loops=budget, memory=False if disable == "memory" else original,
                       loss=mean, ppl=math.exp(min(mean, 700)), tokens=int(counts.sum()),
                       documents=len(counts), windows=len(windows), tokens_per_sec=rate,
                       delta_nll=float(delta.sum() / counts.sum()),
                       delta_ci95=paired_interval(delta, counts) if results else [0.0, 0.0])
            if n_bytes:
                row["bits_per_byte"] = float(losses.sum() / (n_bytes * math.log(2)))
            if balance is not None:
                row["loop_balance"] = disable != "balance"
            results.append(row)
    finally:
        if model.memory is not None:
            model.memory.enabled = original
        if balance is not None:
            model.loop_balance = balance
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--loops", type=int, nargs="+")
    parser.add_argument("--ablate-memory", action="store_true")
    parser.add_argument("--ablate-balance", action="store_true", help="also disable learned gains at maximum depth")
    parser.add_argument("--max-windows", type=int)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.max_windows is not None and args.max_windows < 1:
        parser.error("--max-windows must be positive")
    if args.output and args.output.exists():
        parser.error("output already exists")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    model = load_model_for_inference(args.checkpoint, args.config, args.device)
    budgets = args.loops or list(range(1, model.loops + 1))
    report = {"checkpoint": args.checkpoint.name, "config": config, "results": {}}
    for path in args.input:
        windows = list(evaluation_windows(path, config["context_length"], args.max_windows))
        rows = compare(model, windows, budgets, args.batch_size, args.device, args.ablate_memory, args.ablate_balance)
        report["results"][path.as_posix()] = rows
        print(path, json.dumps(rows, allow_nan=False), flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, allow_nan=False)
            handle.write("\n")


if __name__ == "__main__":
    main()
