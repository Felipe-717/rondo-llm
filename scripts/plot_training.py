"""Plot training JSONL records and write a compact run summary."""

import argparse
import json
import math
from pathlib import Path


def read_log(path):
    records = []
    with Path(path).open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON at {path}:{number}") from exc
            if isinstance(record, dict) and record.get("type") in ("train", "val"):
                records.append(record)
    if not records:
        raise ValueError("log has no training or validation records")
    return records


def summarize(records):
    train = [r for r in records if r.get("type") == "train"]
    val = [r for r in records if r.get("type") == "val"]
    if not train:
        raise ValueError("log has no training records")
    losses = [r["loss"] for r in train]
    last = train[-1]
    elapsed = last.get("elapsed_s", 0)
    return {"initial_loss": losses[0], "final_loss": losses[-1], "min_loss": min(losses),
            "final_val_loss": val[-1].get("val_loss") if val else None,
            "ppl": val[-1].get("val_ppl") if val else None,
            "total_tokens": last.get("trained_tokens", 0), "elapsed_s": elapsed,
            "mean_tokens_per_sec": last.get("trained_tokens", 0) / elapsed if elapsed else 0,
            "skipped_steps": last.get("skipped_steps", 0)}


def plot(records, output_dir, smooth=0.9, prefix=""):
    if not math.isfinite(smooth) or not 0 <= smooth < 1:
        raise ValueError("smooth must be in [0, 1)")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train = [r for r in records if r.get("type") == "train"]
    val = [r for r in records if r.get("type") == "val"]
    summary = summarize(records)
    steps = [r["step"] for r in train]
    loss = [r["loss"] for r in train]
    ema = []
    for value in loss:
        ema.append(value if not ema else smooth * ema[-1] + (1 - smooth) * value)
    fig, ax = plt.subplots()
    ax.plot(steps, loss, alpha=0.4, label="train")
    ax.plot(steps, ema, label="EMA")
    if val:
        ax.plot([r["step"] for r in val], [r["val_loss"] for r in val], label="validation")
    ax.set_xlabel("step")
    ax.set_ylabel("loss")
    ax.legend()
    fig.savefig(output_dir / f"{prefix}loss.png", bbox_inches="tight")
    plt.close(fig)
    for filename, fields in (("lr", ("muon_lr", "adamw_lr")),
                             ("grad_norm", ("grad_norm",)), ("tokens_per_sec", ("tokens_per_sec",))):
        fig, ax = plt.subplots()
        for field in fields:
            points = [(r["step"], r[field]) for r in train if field in r]
            if points:
                ax.plot(*zip(*points), label=field)
        ax.set_xlabel("step")
        ax.set_ylabel(filename)
        if ax.lines:
            ax.legend()
        fig.savefig(output_dir / f"{prefix}{filename}.png", bbox_inches="tight")
        plt.close(fig)
    (output_dir / f"{prefix}summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", required=True)
    parser.add_argument("--log2")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--smooth", type=float, default=0.9)
    args = parser.parse_args()
    plot(read_log(args.log), args.output_dir, args.smooth)
    if args.log2:
        plot(read_log(args.log2), args.output_dir, args.smooth, "sft_")


if __name__ == "__main__":
    main()
