"""Group-relative updates from a frozen reasoning SFT reference."""

import argparse
import copy
import json
import math
from pathlib import Path
import random

import torch

from rondo.chat import IM_END, encode_prompt
from rondo.data import TOKENIZER_REVISION, load_local_tokenizer
from rondo.inference import load_model_for_inference
from rondo.optim import build_optimizer
from scripts.eval_stages import extract_answer
from scripts.sft import atomic_save, batch_response_logp, prompt_key, read_examples, sha256


def reward(text, expected, truncated=False):
    answer, marked = extract_answer(text)
    return float(answer == expected) + 0.05 * marked - 0.1 * truncated


def advantages(rewards, eps=1e-8):
    if rewards.max() == rewards.min():
        return torch.zeros_like(rewards)
    return (rewards - rewards.mean()) / (rewards.std(unbiased=False) + eps)


def grpo_loss(current, old, reference, advantage, beta, clip):
    ratio = (current - old.detach()).exp()
    objective = torch.minimum(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage)
    delta = reference.detach() - current
    kl = delta.expm1() - delta
    return (-objective + beta * kl).mean(), kl.detach().mean()


@torch.no_grad()
def rollouts(model, prefix, n, cap, temperature, stops, device, loops):
    """Sample n continuations as one batch; each keeps its stop token and per-token logps."""
    seqs = torch.tensor([prefix] * n, device=device)
    kwargs = {"loops": loops, **({"last_only": True} if hasattr(model, "forward_features") else {})}
    stop = torch.tensor(sorted(stops), device=device)
    finished = torch.zeros(n, dtype=torch.bool, device=device)
    tokens, logps = [], []
    for _ in range(cap):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.device(device).type == "cuda"):
            logits = model(seqs, **kwargs)[:, -1].float()
        scores = torch.log_softmax(logits / temperature, dim=-1)
        token = torch.multinomial(scores.exp(), 1)
        tokens.append(token[:, 0])
        logps.append(scores.gather(1, token)[:, 0])
        seqs = torch.cat([seqs, token], dim=1)
        finished |= torch.isin(token[:, 0], stop)
        if finished.all():
            break
    logps = torch.stack(logps, 1)
    out = []
    for i, ids in enumerate(torch.stack(tokens, 1).tolist()):
        end = next((j + 1 for j, t in enumerate(ids) if t in stops), len(ids))
        out.append((ids[:end], logps[i, :end]))
    return out


def run_group(model, reference, tokenizer, row, config, args, optimizer=None):
    # Keep eval mode even with gradients so dropout cannot change the behavior policy.
    prefix = encode_prompt(tokenizer, row["messages"][:-1])
    cap = min(args.max_new_tokens, config["context_length"] - len(prefix))
    if cap < 1 or type(row.get("answer")) is not int:
        raise ValueError("need a prompt with response space and integer answer")
    stops = {IM_END, tokenizer.eos_token_id}
    samples, scores, correct, lengths = [], [], [], []
    loops = config["loops"]
    for ids, old in rollouts(model, prefix, args.group_size, cap, args.temperature, stops, args.device, loops):
        truncated = ids[-1] not in stops
        content = ids if truncated else ids[:-1]
        text = tokenizer.decode(content)
        scores.append(reward(text, row["answer"], truncated))
        correct.append(extract_answer(text)[0] == row["answer"])
        lengths.append(len(content))
        encoded = (prefix + ids, [-100] * len(prefix) + ids)
        samples.append((encoded, old))
    rewards = torch.tensor(scores, device=args.device)
    adv = advantages(rewards)
    flat = max(scores) == min(scores)
    update = optimizer is not None and not flat
    kwargs = dict(loops=loops, per_token=True, temperature=args.temperature)
    with torch.no_grad():
        refs = [batch_response_logp(reference, [item], args.device, **kwargs)[0] for item, _ in samples]
    for _ in range(args.updates if update else 1):
        loss_sum = kl_sum = 0.0
        if update:
            optimizer.zero_grad(set_to_none=True)
        for i, (item, old) in enumerate(samples):
            with torch.set_grad_enabled(update):
                current, _ = batch_response_logp(model, [item], args.device, **kwargs)
                loss, kl = grpo_loss(current, old, refs[i], adv[i], args.beta, args.clip)
                if update:
                    (loss / args.group_size).backward()
                loss_sum += loss.detach()
                kl_sum += kl
        if update:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
    return {"reward": rewards.mean().item(), "accuracy": sum(correct) / args.group_size,
            "zero_variance": float(flat), "mean_length": sum(lengths) / args.group_size,
            "kl": kl_sum.item() / args.group_size, "loss": loss_sum.item() / args.group_size}


def train(args):
    if (args.group_size < 2 or min(args.steps, args.updates, args.max_new_tokens, args.log_every,
                                  args.save_every, args.val_groups) < 1 or args.eval_every < 0
            or not 0 < args.clip < 1 or not 0 <= args.beta < math.inf
            or not all(0 < v < math.inf for v in (args.temperature, args.lr_muon, args.lr_adamw))):
        raise ValueError("invalid GRPO parameters")
    inputs = {p.resolve() for p in (args.config, args.sft, args.data, args.validation)}
    if args.policy:
        inputs.add(args.policy.resolve())
    if args.output.resolve() in inputs or args.log_file.resolve() in inputs | {args.output.resolve()}:
        raise ValueError("input, output and log paths must be distinct")
    train_rows, validation = read_examples(args.data), read_examples(args.validation)
    if any(type(row.get("answer")) is not int for row in train_rows):
        raise ValueError("every training prompt needs an integer answer")
    if set(map(prompt_key, train_rows)).intersection(map(prompt_key, validation)):
        raise ValueError("training and validation prompts overlap")
    if torch.load(args.sft, map_location="cpu", weights_only=True).get("format") != "rondo-sft-1":
        raise ValueError("reference must be a reasoning SFT checkpoint")
    torch.manual_seed(args.seed)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    tokenizer = load_local_tokenizer()
    reference = load_model_for_inference(args.sft, args.config, args.device)
    model = load_model_for_inference(args.policy, args.config, args.device) if args.policy else copy.deepcopy(reference)
    reference.requires_grad_(False)
    optimizer = build_optimizer(model, muon_lr=args.lr_muon, adamw_lr=args.lr_adamw)
    random.Random(args.seed).shuffle(train_rows)
    metadata = {"config": config, "tokenizer_revision": TOKENIZER_REVISION, "seed": args.seed,
                "sft_sha256": sha256(args.sft), "data_sha256": sha256(args.data),
                "validation_sha256": sha256(args.validation), "group_size": args.group_size,
                "beta": args.beta, "clip": args.clip, "temperature": args.temperature,
                "updates": args.updates, "max_new_tokens": args.max_new_tokens}
    if args.policy:
        metadata["policy_sha256"] = sha256(args.policy)
    args.log_file.parent.mkdir(parents=True, exist_ok=True)
    with args.log_file.open("a", encoding="utf-8", newline="\n") as log:
        def report(kind, step, rows):
            metrics = {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]}
            line = json.dumps({"type": kind, "step": step, "groups": len(rows), **metrics}, allow_nan=False)
            print(line, flush=True)
            print(line, file=log, flush=True)

        pending = []
        total = min(args.steps, len(train_rows))
        for step, row in enumerate(train_rows[:total], 1):
            pending.append(run_group(model, reference, tokenizer, row, config, args, optimizer))
            if step % args.log_every == 0 or step == total:
                report("train", step, pending)
                pending.clear()
            if args.eval_every and (step % args.eval_every == 0 or step == total):
                with torch.random.fork_rng(devices=[] if args.device == "cpu" else None):
                    torch.manual_seed(args.seed)
                    report("val", step, [run_group(model, reference, tokenizer, r, config, args)
                                         for r in validation[:args.val_groups]])
            if step % args.save_every == 0 or step == total:
                atomic_save(args.output, {"format": "rondo-grpo-1", "model": model.state_dict(),
                                          "metadata": {**metadata, "steps": step}})


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "sft", "data", "validation", "output", "log-file"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--policy", type=Path, help="optional DPO initialization, reference remains SFT")
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--updates", type=int, default=2)
    p.add_argument("--temperature", type=float, default=0.9)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--beta", type=float, default=0.04)
    p.add_argument("--lr-muon", type=float, default=0.0001)
    p.add_argument("--lr-adamw", type=float, default=1e-6)
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--val-groups", type=int, default=4)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    return p


if __name__ == "__main__":
    train(parser().parse_args())
