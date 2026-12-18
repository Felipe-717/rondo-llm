"""Compare completed Spanish training runs to the ungated mixed-depth control."""

import argparse
from itertools import islice
import json
import math
from pathlib import Path

import torch

from rondo.data import TokenizedDataset
from rondo.depth import mixed_depths
from rondo.inference import load_model_for_inference
from scripts.compare_loops import paired_interval, score


def compare_schedules(plan, reference):
    """For custom schedules require identical work at every update."""
    custom = plan.get("depth_cycle") or reference.get("depth_cycle")
    if not custom and plan["variant"] != "balanced":
        return
    if plan["mixed_depth_steps"] != reference["mixed_depth_steps"]:
        raise ValueError("different mixed-depth schedule")
    if custom:
        for step in range(plan["mixed_depth_steps"]):
            work = [sum(mixed_depths(step, p["accum_steps"], p["config"]["loops"], p.get("depth_cycle")))
                    for p in (plan, reference)]
            if work[0] != work[1]:
                raise ValueError(f"different total loop count at mixed update {step + 1}")


def check_plan(run, reference, manifests):
    plan = json.loads((run / "plan.json").read_text(encoding="utf-8"))
    if not plan["target_met"] or plan["manifests"] != manifests:
        raise ValueError(f"{run}: different manifests or incomplete plan")
    if reference:
        # Older plans record wiki_fraction; newer ones record the whole mix.
        for key in ("tokens", "by_source", "steps", "seed", "micro_batch", "accum_steps", "wiki_fraction", "mix"):
            if plan.get(key) != reference.get(key):
                raise ValueError(f"{run}: different {key}")
        for key in ("vocab_size", "width", "n_heads", "ffn_hidden", "context_length", "ngram_memory"):
            if plan["config"][key] != reference["config"][key]:
                raise ValueError(f"{run}: different {key}")
        compare_schedules(plan, reference)
    elif plan["variant"] != "mixed":
        raise ValueError("first run must be the mixed control")
    checkpoint = torch.load(run / "pretrain.pt", map_location="meta", weights_only=True, mmap=True)
    cursor = checkpoint["cursor"]
    meta = checkpoint["metadata"]
    architecture = meta["architecture_config"]
    training = architecture["training"]
    if (cursor["step"] != plan["steps"] or cursor["trained_tokens"] != plan["tokens"]
            or cursor["mix_state"]["tokens"] != plan["by_source"]
            or meta["dataset_identity"]["manifest_sha256"] != manifests[0]
            or architecture["mixture"]["secondary_manifest_sha256"] != manifests[1]
            or training["seed"] != plan["seed"] or training["total_steps"] != plan["steps"]
            or training.get("mixed_depth_steps", 0) != plan["mixed_depth_steps"]
            or training.get("depth_cycle") != plan.get("depth_cycle")
            or training.get("micro_batch", 1) != plan["micro_batch"]
            or training.get("accum_steps", 1) != plan["accum_steps"]
            or architecture["model"] != plan["config"]):
        raise ValueError(f"{run}: checkpoint does not match the completed plan")
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--runs", type=Path, nargs="+", required=True, help="mixed first, then matched runs")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-windows", type=int, help="limit validation windows per source")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.batch_size < 1:
        parser.error("use a new output and a positive batch size")
    if args.max_windows is not None and args.max_windows < 1:
        parser.error("--max-windows must be positive")
    datasets = {name: TokenizedDataset(args.data / (name + "-prepared"), "validation")
                for name in ("web", "wiki")}
    manifests = [ds.start_cursor()["manifest_sha256"] for ds in datasets.values()]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    control, reference, report = None, {}, {}
    ungated = {}
    for run in args.runs:
        plan = check_plan(run, control, manifests)
        variant = plan["variant"]
        if plan.get("depth_cycle"):
            variant += "-" + "".join(map(str, plan["depth_cycle"]))
        if not control:
            control = plan
            report = {"control": control, "results": {}}
            if args.max_windows is not None:
                report["max_windows"] = args.max_windows
        if variant in report["results"]:
            parser.error("one run per variant and seed")
        model = load_model_for_inference(run / "pretrain.pt", run / "config.json", device)
        depths = range(1, model.loops + 1) if plan["mixed_depth_steps"] else [model.loops]
        if plan.get("depth_cycle") and plan["mixed_depth_steps"] == plan["steps"]:
            depths = sorted(set(plan["depth_cycle"]))
        for source, ds in datasets.items():
            for k in depths:
                stream = ds.iter_windows(plan["config"]["context_length"])
                windows = (window for window, _ in islice(stream, args.max_windows))
                nll, counts, speed = score(model, windows, k, args.batch_size, device)
                if plan is control:
                    reference[source, k] = nll
                if (source, k) not in reference:
                    parser.error("the first run must cover all compared depths")
                base = reference[source, k]
                difference = nll - base
                loss = float(nll.sum() / counts.sum())
                row = {"source": source, "loops": k, "tokens": int(counts.sum()), "documents": len(nll),
                       "loss": loss, "ppl": math.exp(min(loss, 700)), "tokens_per_sec": speed,
                       "delta_nll": float(difference.sum() / counts.sum()),
                       "delta_ci95": paired_interval(difference, counts)}
                if plan.get("depth_cycle"):
                    key = (tuple(plan["depth_cycle"]), source, k)
                    if plan["variant"] == "mixed":
                        ungated[key] = nll
                    elif key in ungated:
                        effect = nll - ungated[key]
                        row["delta_vs_same_cycle"] = float(effect.sum() / counts.sum())
                        row["same_cycle_ci95"] = paired_interval(effect, counts)
                report["results"].setdefault(variant, []).append(row)
                print(variant, source, k, f"loss={loss:.6f}", row["delta_ci95"], flush=True)
        del model
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
