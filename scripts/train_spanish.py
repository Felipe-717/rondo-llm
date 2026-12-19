"""Plan or run a fresh Rondo experiment. Always count full batches before WSD."""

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


DEFAULT_MIX = {"web": 45, "edu": 20, "wiki": 15, "books": 10, "en": 10}
ENGLISH_MIX = {"edu-en": 45, "dclm": 25, "cosmo": 15, "wiki-en": 10, "math": 5}


def parse_mix(items):
    """Parse ``name=weight`` items in order, e.g. ``web=45 edu=20``."""
    mix = {}
    for item in items:
        name, sep, weight = item.partition("=")
        if not sep or not name or name in mix or not weight.isdigit() or int(weight) < 1:
            raise ValueError(f"invalid mix item {item!r}; use unique name=positive_integer")
        mix[name] = int(weight)
    if len(mix) < 2:
        raise ValueError("a mix needs at least two sources")
    return mix


def plan_batches(samples, group_size, context, target, sources=(PRIMARY, SECONDARY), *, hard_cap=False):
    """Count the same atomic groups the trainer consumes, excluding partial tails."""
    if min(group_size, context, target) < 1:
        raise ValueError("group size, context and target must be positive")
    totals = {source: 0 for source in sources}
    steps = 0
    rounded_down = False
    iterator = iter(samples)
    while sum(totals.values()) < target:
        group = list(islice(iterator, group_size))
        if len(group) < group_size:
            break
        if hard_cap and sum(totals.values()) + sum(len(ids) for _, ids, _ in group) > target:
            rounded_down = steps > 0
            break
        for source, ids, _ in group:
            totals[source] += len(ids)
        steps += 1
    tokens = sum(totals.values())
    slots = steps * group_size * context
    return {"steps": steps, "tokens": tokens, "by_source": totals, "target_met": tokens >= target or rounded_down,
            "padding_fraction": 1 - tokens / slots if slots else None}


def plan_mix(primary, secondary, context, group_size, target, fraction, *, hard_cap=False):
    """Two-source plan with the trainer's primary/secondary names."""
    weights = _mixture_weights(secondary, fraction)
    return plan_sources({PRIMARY: (primary, weights[PRIMARY]), SECONDARY: (secondary, weights[SECONDARY])},
                        context, group_size, target, hard_cap=hard_cap)


def plan_sources(sources, context, group_size, target, *, hard_cap=False):
    """Plan ``{name: (manifest.json, weight)}`` exactly as the trainer will mix it."""
    def samples(dataset, source):
        for window, cursor in dataset.iter_windows(context):
            yield source, window["target_ids"], cursor

    datasets = {name: TokenizedDataset(path.parent, "train") for name, (path, _) in sources.items()}
    hashes = [ds.start_cursor()["manifest_sha256"] for ds in datasets.values()]
    if len(set(hashes)) != len(hashes):
        raise ValueError("the prepared sources must differ")
    for dataset in datasets.values():
        tokenizer = dataset.manifest["tokenizer"]
        if (tokenizer["name"], tokenizer["revision"]) != (TOKENIZER_NAME, TOKENIZER_REVISION):
            raise ValueError("use the pinned SmolLM tokenizer for every source")
    state = MixState(weights={name: weight for name, (_, weight) in sources.items()})
    stream = mix_samples({name: samples(ds, name) for name, ds in datasets.items()}, state=state)
    plan = plan_batches(stream, group_size, context, target, sources=tuple(sources), hard_cap=hard_cap)
    if hard_cap:
        plan["unused_tokens"] = target - plan["tokens"]
    plan["manifests"] = hashes
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True, help="contains <source>-prepared/ for each --mix source")
    parser.add_argument("--output", type=Path, required=True, help="separate directory per variant and seed")
    parser.add_argument("--target-tokens", type=int, required=True)
    parser.add_argument("--variant", choices=VARIANTS, default="x3")
    parser.add_argument("--profile", choices=("es", "en"), default="es")
    parser.add_argument("--mix", nargs="+",
                        help="token weights per source, first is primary")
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
    try:
        mix = parse_mix(args.mix) if args.mix else (ENGLISH_MIX if args.profile == "en" else DEFAULT_MIX)
    except ValueError as exc:
        parser.error(str(exc))
    config = variant_config(json.loads(args.config.read_text(encoding="utf-8")), args.variant)
    manifests = {name: args.data / f"{name}-prepared" / "manifest.json" for name in mix}
    group = args.micro_batch * args.accum_steps
    names = list(mix)
    if len(mix) == 2:
        # Two sources keep the trainer's legacy primary/secondary names, checkpoints and plans.
        fraction = mix[names[1]] / sum(mix.values())
        primary, secondary = manifests.values()
        plan = plan_mix(primary, secondary, config["context_length"], group, args.target_tokens, fraction,
                        hard_cap=args.profile == "en")
        trainer_mix = dict(secondary_manifest_path=secondary, secondary_fraction=fraction)
    else:
        primary = manifests[names[0]]
        sources = {name: (manifests[name], mix[name]) for name in names}
        plan = plan_sources(sources, config["context_length"], group, args.target_tokens,
                            hard_cap=args.profile == "en")
        trainer_mix = dict(mix_sources=sources)
    steps = plan["steps"]
    plan.update(variant=args.variant, config=config, target_tokens=args.target_tokens, seed=args.seed,
                micro_batch=args.micro_batch, accum_steps=args.accum_steps, mix=mix,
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
        **trainer_mix,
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
    print(json.dumps(result, allow_nan=False, default=float))  # the mix report holds Fractions


if __name__ == "__main__":
    main()
