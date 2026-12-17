"""Paired NLL at 3 passes: message and attnres vs add, per seed and source."""
from itertools import islice
import json
from pathlib import Path

import numpy as np
import torch

from rondo.data import TokenizedDataset
from rondo.inference import load_model_for_inference
from scripts.compare_loops import paired_interval, score

root = Path("runs/loop-modes")
data = Path("data/rondo-es-pilot")
device = "cuda"
report = {}
for seed in (0, 1, 2):
    base = {}
    for mode in ("add", "message", "attnres"):
        run = root / f"{mode}-s{seed}"
        if not (run / "pretrain.pt").exists():
            continue
        model = load_model_for_inference(run / "pretrain.pt", run / "config.json", device)
        for source in ("web", "wiki"):
            ds = TokenizedDataset(data / f"{source}-prepared", "validation")
            windows = (w for w, _ in ds.iter_windows(512))
            nll, counts, speed = score(model, windows, 3, 4, device)
            row = {"loss": float(nll.sum() / counts.sum()), "tokens": int(counts.sum()), "tok_s": speed}
            if mode == "add":
                base[source] = nll
            elif source in base:
                delta = nll - base[source]
                row["delta_vs_add"] = float(delta.sum() / counts.sum())
                row["ci95"] = paired_interval(delta, counts)
            if mode == "message":
                row["gates_mean_abs"] = [float(g.abs().mean()) for g in model.loop_message]
            report.setdefault(f"s{seed}", {}).setdefault(mode, {})[source] = row
            print(seed, mode, source, json.dumps(row), flush=True)
        del model
summary = {}
for mode in ("add", "message", "attnres"):
    for source in ("web", "wiki"):
        vals = [report[s][mode][source] for s in report if mode in report[s]]
        if vals:
            summary[f"{mode}/{source}"] = {
                "loss_mean": float(np.mean([v["loss"] for v in vals])),
                "delta_by_seed": [v.get("delta_vs_add") for v in vals]}
report["summary"] = summary
print(json.dumps(summary, indent=2))
Path("docs/results/loop-modes-pilot.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
