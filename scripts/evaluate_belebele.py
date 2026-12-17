"""Test-only Belebele diagnostic. Rank answer text by mean conditional log-probability."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from rondo.data import load_local_tokenizer
from rondo.inference import load_model_for_inference
from scripts.compare_loops import paired_interval


def encode_question(row, tokenizer, context):
    """Use one common prefix for all choices, dropping only passage suffixes if needed."""
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    labels = {"spa_Latn": ("Texto", "Pregunta", "Respuesta"),
              "eng_Latn": ("Passage", "Question", "Answer")}
    passage, question, answer = labels[row["dialect"]]
    start = encode(passage + ":")
    body = encode(" " + row["flores_passage"])
    tail = encode(f"\n{question}: {row['question']}\n{answer}:")
    options = [encode(" " + row[f"mc_answer{i}"]) for i in range(1, 5)]
    room = context + 1 - len(start) - len(tail) - max(map(len, options))
    correct = int(row["correct_answer_num"]) - 1
    if room < 1 or not all(options) or not 0 <= correct < 4:
        raise ValueError("invalid choices or question too long")
    return start + body[:room] + tail, options, correct, len(body) > room


@torch.no_grad()
def scores(model, items, device, context, loops=None):
    """Only project hidden positions that predict answer tokens."""
    sequences, positions, targets, counts = [], [], [], []
    for prefix, options, _, _ in items:
        for answer in options:
            sequences.append(prefix + answer[:-1])
            positions.extend((len(sequences) - 1, len(prefix) - 1 + i) for i in range(len(answer)))
            targets.extend(answer)
            counts.append(len(answer))
    length = max(map(len, sequences))
    cuda = torch.device(device).type == "cuda"
    if cuda:
        length = min(context, 128 * ((length + 127) // 128))
    inputs = torch.tensor([s + [0] * (length - len(s)) for s in sequences], device=device)
    rows, columns = torch.tensor(positions, device=device).T
    with torch.autocast("cuda", dtype=torch.bfloat16) if cuda else nullcontext():
        hidden = model.forward_features(inputs, loops=loops)
        logits = model.lm_head(hidden[rows, columns])
    logp = -F.cross_entropy(logits.float(), torch.tensor(targets, device=device), reduction="none")
    means = torch.stack([part.mean() for part in logp.split(counts)]).reshape(-1, 4)
    if not torch.isfinite(means).all():
        raise ValueError("non-finite answer score")
    return means.cpu().numpy()


def summarize(correct, groups, baseline):
    group_count = int(max(groups)) + 1
    counts = np.bincount(groups)
    hits = np.bincount(groups, weights=correct)
    diff = np.bincount(groups, weights=correct - baseline)
    return {"items": len(groups), "passages": group_count, "correct": int(hits.sum()),
            "accuracy": float(correct.mean()), "ci95": paired_interval(hits, counts),
            "delta_vs_first": float((correct - baseline).mean()),
            "delta_ci95": paired_interval(diff, counts)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--checkpoints", required=True, nargs="+", type=Path)
    parser.add_argument("--input", required=True, nargs="+", type=Path)
    parser.add_argument("--batch-size", type=int, default=2, help="questions per batch (4 sequences each)")
    parser.add_argument("--loops", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.batch_size < 1 or args.output.exists():
        parser.error("use a positive batch size and a new output file")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = json.loads(args.config.read_text(encoding="utf-8"))
    context = config["context_length"]
    tokenizer = load_local_tokenizer()
    datasets = {}
    for path in args.input:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        if not rows or len({row["dialect"] for row in rows}) != 1:
            parser.error("expected one language per nonempty input file")
        rows.sort(key=lambda r: len(r["flores_passage"]))
        groups = np.unique([r["flores_passage"] for r in rows], return_inverse=True)[1]
        items = [encode_question(r, tokenizer, context) for r in rows]
        datasets[path.as_posix()] = (items, groups)
    report = {"protocol": "mean_logp_per_answer_token_v1", "loops": args.loops or config["loops"],
              "results": {}}
    reference = {}
    for checkpoint in args.checkpoints:
        model = load_model_for_inference(checkpoint, args.config, device)
        results = report["results"][checkpoint.as_posix()] = {}
        for path, (items, groups) in datasets.items():
            values = np.concatenate([scores(model, items[i:i + args.batch_size], device, context, args.loops)
                                     for i in range(0, len(items), args.batch_size)])
            labels = np.array([item[2] for item in items])
            hits = (values.argmax(axis=1) == labels).astype(float)
            result = summarize(hits, groups, reference.setdefault(path, hits))
            result["truncated_passages"] = sum(item[3] for item in items)
            result["ties"] = int(((values == values.max(axis=1, keepdims=True)).sum(axis=1) > 1).sum())
            results[path] = result
            print(checkpoint.name, path, result, flush=True)
        del model
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
