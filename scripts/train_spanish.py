"""Plan or run a fresh Rondo-ES experiment. Always count full batches before WSD."""

import argparse
from itertools import islice
import json
import math
from pathlib import Path

from rondo.data import TOKENIZER_NAME, TOKENIZER_REVISION, TokenizedDataset
from rondo.depth import validate_cycle
from rondo.mix import PRIMARY, SECONDARY, MixState, mix_samples
from scripts.train_prepared import _mixture_weights, require_native_cuda_bf16, train_prepared


VARIANTS = ("x1", "x2", "x3", "mixed", "balanced")


def variant_config(config, variant):
    if variant not in VARIANTS or config.get("ngram_memory") is not False or config["loops"] != 3:
        raise ValueError("expected a three-loop Rondo-ES config and a valid variant")
    loops = int(variant[1:]) if variant.startswith("x") else config["loops"]
    return {**config, "loops": loops, "loop_balance": variant == "balanced"}


def plan_batches(samples, group_size, context, target):
    """Count the same atomic groups the trainer consumes, excluding partial tails."""
    if min(group_size, context, target) < 1:
        raise ValueError("group size, context and target must be positive")
    totals = {PRIMARY: 0, SECONDARY: 0}
    steps = 0
    iterator = iter(samples)
    while sum(totals.values()) < target:
        group = list(islice(iterator, group_size))
        if len(group) < group_size:
            break
        for source, ids, _ in group:
            totals[source] += len(ids)
        steps += 1
    tokens = sum(totals.values())
    slots = steps * group_size * context
    return {"steps": steps, "tokens": tokens, "by_source": totals, "target_met": tokens >= target,
            "padding_fraction": 1 - tokens / slots if slots else None}


def plan_mix(primary, secondary, context, group_size, target, fraction):
    def samples(dataset, source):
        for window, cursor in dataset.iter_windows(context):
            yield source, window["target_ids"], cursor

    first, second = (TokenizedDataset(path.parent, "train") for path in (primary, secondary))
    if first.start_cursor() == second.start_cursor():
        raise ValueError("the prepared sources must differ")
    for dataset in (first, second):
        tokenizer = dataset.manifest["tokenizer"]
        if (tokenizer["name"], tokenizer["revision"]) != (TOKENIZER_NAME, TOKENIZER_REVISION):
            raise ValueError("use the pinned SmolLM tokenizer for both sources")
    state = MixState(weights=_mixture_weights(secondary, fraction))
    stream = mix_samples(samples(first, PRIMARY), samples(second, SECONDARY), state=state)
    plan = plan_batches(stream, group_size, context, target)
    plan["manifests"] = [ds.start_cursor()["manifest_sha256"] for ds in (first, second)]
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True, help="contains web-prepared/ and wiki-prepared/")
    parser.add_argument("--output", type=Path, required=True, help="separate directory per variant and seed")
    parser.add_argument("--target-tokens", type=int, required=True)
    parser.add_argument("--variant", choices=VARIANTS, default="balanced")
    parser.add_argument("--wiki-fraction", type=float, default=0.2)
    parser.add_argument("--mixed-fraction", type=float, help="final mixed fraction (default 0.25, or 1 with --depth-cycle)")
    parser.add_argument("--depth-cycle", type=int, nargs="+", help="custom recurring budgets, e.g. 2 2 3 2 3 3")
    parser.add_argument("--micro-batch", type=int, default=1)
    parser.add_argument("--accum-steps", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-run-steps", type=int)
    parser.add_argument("--checkpoint-every", type=int, help="optimizer updates between saves (default: ~10 saves)")
    parser.add_argument("--eval-windows", type=int, default=256)
    parser.add_argument("--train", action="store_true", help="otherwise just print the token/step plan")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.micro_batch, args.accum_steps, args.target_tokens, args.eval_windows) <= 0:
        parser.error("positive batch, accumulation, target and evaluation sizes required")
    if args.checkpoint_every is not None and args.checkpoint_every < 1:
        parser.error("--checkpoint-every must be positive")
    if args.mixed_fraction is None:
        args.mixed_fraction = 1.0 if args.depth_cycle else 0.25
    if not 0 < args.mixed_fraction <= 1:
        parser.error("mixed fraction must be in (0, 1]")
    mixed = args.variant in ("mixed", "balanced")
    if args.depth_cycle:
        if not mixed:
            parser.error("custom depth cycles are only valid with mixed or balanced")
        validate_cycle(args.depth_cycle, 3)
    if mixed and not args.depth_cycle and args.accum_steps < 3:
        parser.error("mixed depth needs at least three accumulation microbatches")
    config = variant_config(json.loads(args.config.read_text(encoding="utf-8")), args.variant)
    primary = args.data / "web-prepared" / "manifest.json"
    secondary = args.data / "wiki-prepared" / "manifest.json"
    plan = plan_mix(primary, secondary, config["context_length"], args.micro_batch * args.accum_steps,
                    args.target_tokens, args.wiki_fraction)
    steps = plan["steps"]
    plan.update(variant=args.variant, config=config, target_tokens=args.target_tokens, seed=args.seed,
                micro_batch=args.micro_batch, accum_steps=args.accum_steps, wiki_fraction=args.wiki_fraction,
                mixed_depth_steps=math.ceil(steps * args.mixed_fraction) if mixed else 0,
                eval_windows=args.eval_windows)
    if args.depth_cycle:
        plan["depth_cycle"] = args.depth_cycle
    print(json.dumps(plan, indent=2), flush=True)
    if not args.train:
        return
    if not plan["target_met"]:
        parser.error("not enough complete batches. Prepare more data or reduce --target-tokens")
    require_native_cuda_bf16()
    output = args.output
    run_config, run_plan = output / "config.json", output / "plan.json"
    if args.resume:
        if (json.loads(run_plan.read_text(encoding="utf-8")) != plan or
                json.loads(run_config.read_text(encoding="utf-8")) != config):
            parser.error("resume must use the original plan and config")
    else:
        output.mkdir(parents=True, exist_ok=False)
        run_config.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        run_plan.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    result = train_prepared(
        run_config, primary, output / "pretrain.pt", total_steps=steps, seed=args.seed,
        secondary_manifest_path=secondary, secondary_fraction=args.wiki_fraction,
        mixed_depth_steps=plan["mixed_depth_steps"], depth_cycle=args.depth_cycle, accum_steps=args.accum_steps,
        micro_batch=args.micro_batch, max_run_steps=args.max_run_steps, resume=args.resume,
        log_file=output / "train.jsonl", log_every=max(1, steps // 100),
        eval_every=max(1, steps // 10), eval_windows=args.eval_windows,
        checkpoint_every=args.checkpoint_every or max(1, steps // 10),
    )
    if result["step"] == steps:
        if result["trained_tokens"] != plan["tokens"] or result["mix"]["tokens"] != plan["by_source"]:
            raise RuntimeError("token counts differ from the preflight")
    elif result["stop_reason"] != "run_cap":
        raise RuntimeError("training stopped before the planned horizon")
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
