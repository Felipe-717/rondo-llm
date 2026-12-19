"""Seeded zero-shot English benchmarks for Rondo, using plain text for every checkpoint."""

import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
import json
from pathlib import Path
import random
import re
from statistics import mean
from time import perf_counter

import torch

from rondo.chat import IM_END, _encode
from rondo.data import load_local_tokenizer
from rondo.inference import load_model_for_inference
from scripts.eval_stages import SUFFIX_EN

# Repository, revision, configuration, split, sample size. PIQA and SIQA use HF's
# pinned Parquet conversions, so neither requires running a dataset script.
ARC = ("allenai/ai2_arc", "210d026faf9955653af8916fad021475a3f00453")
TASKS = {
    "hellaswag": ("Rowan/hellaswag", "218ec52e09a7e7462a5400043bb9a69a41d06b76", None, "validation", 256),
    "arc_easy": (*ARC, "ARC-Easy", "test", 256),
    "arc_challenge": (*ARC, "ARC-Challenge", "test", 128),
    "piqa": ("ybisk/piqa", "142c51238b3ca2bc61e9a075913871b8b600e8e1", "plain_text", "validation", 256),
    "winogrande": ("allenai/winogrande", "01e74176c63542e6b0bcb004dcdea22d94fb67b5",
                   "winogrande_xl", "validation", 128),
    "boolq": ("google/boolq", "35b264d03638db9f4ce671b711558bf7ff0f80d5", None, "validation", 128),
    "lambada": ("EleutherAI/lambada_openai", "900124bf3b8235c6daf21033af9948b3f07346c4", "default", "test", 256),
    "siqa": ("allenai/social_i_qa", "537a2ec8ec565adc0b70b70752893e59e024df26", "default", "validation", 128),
    "mmlu": ("cais/mmlu", "c30699e8356da336a370243923dbaf21066bb9fe", "all", "test", 114),
    "gsm8k": ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866", "main", "test", 16),
}


def dataset(task):
    from datasets import load_dataset

    repo, revision, config, split, _ = TASKS[task]
    if task in ("piqa", "siqa"):
        path = f"hf://datasets/{repo}@{revision}/{config}/{split}/0000.parquet"
        return load_dataset("parquet", data_files={split: path}, split=split)
    return load_dataset(repo, name=config, revision=revision, split=split)


def indices(task, rows, seed, limit=None):
    rng = random.Random(seed)
    count = TASKS[task][-1]
    if task != "mmlu":
        return rng.sample(range(len(rows)), min(count, limit or count, len(rows)))
    subjects = defaultdict(list)
    for i, row in enumerate(rows):
        subjects[row["subject"]].append(i)
    # One round across subjects before taking a second question from any.
    groups = [rng.sample(group, min(len(group), 2)) for group in subjects.values()]
    rng.shuffle(groups)
    return [group[i] for i in range(2) for group in groups if i < len(group)][:limit or count]


def clean_ending(text):
    return " ".join(re.sub(r"\[.*?\]", "", text.replace(" [title]", ". ")).split())


def choices(task, row):
    """Return (context, continuation) pairs and the zero-based correct index."""
    if task == "hellaswag":
        prompt = clean_ending(f"{row['activity_label']}: {row['ctx_a']} {row['ctx_b'].capitalize()}")
        answers, gold = list(map(clean_ending, row["endings"])), int(row["label"])
    elif task.startswith("arc_"):
        prompt = f"Question: {row['question']}\nAnswer:"
        answers = row["choices"]["text"]
        gold = row["choices"]["label"].index(row["answerKey"])
    elif task == "piqa":
        prompt = "Question: " + row["goal"] + "\nAnswer:"
        answers, gold = [row["sol1"], row["sol2"]], int(row["label"])
    elif task == "winogrande":
        left, right = row["sentence"].split("_", 1)
        return [(left + row[k], right) for k in ("option1", "option2")], int(row["answer"]) - 1
    elif task == "boolq":
        prompt = row["passage"] + "\nQuestion: " + row["question"].rstrip("?") + "?\nAnswer:"
        answers, gold = ["no", "yes"], int(row["answer"])
    elif task == "lambada":
        prompt, word = row["text"].rstrip().rsplit(" ", 1)
        return [(prompt, " " + word)], 0
    elif task == "siqa":
        prompt = f"{row['context']}\nQuestion: {row['question']}\nAnswer:"
        answers, gold = [row["answer" + k] for k in "ABC"], int(row["label"]) - 1
    elif task == "mmlu":
        answers, gold = "ABCD", int(row["answer"])
        options = "\n".join(f"{k}. {a}" for k, a in zip(answers, row["choices"], strict=True))
        prompt = f"{row['question']}\n{options}\nAnswer:"
    else:
        raise ValueError(task)
    return [(prompt.rstrip(), " " + a.strip()) for a in answers], gold


def encode_options(tokenizer, pairs, context=512):
    encoded = [(_encode(tokenizer, p), _encode(tokenizer, a)) for p, a in pairs]
    room = context - max(len(a) for _, a in encoded)
    if room < 1 or any(not p or not a for p, a in encoded):
        return [], True
    return [(p[-room:], a) for p, a in encoded], any(len(p) > room for p, _ in encoded)


def selected_logits(model, sequences, positions, device):
    # Right padding cannot affect earlier causal states. Project only scored positions.
    ids = torch.nn.utils.rnn.pad_sequence([torch.tensor(s) for s in sequences], batch_first=True).to(device)
    rows, cols = torch.tensor(positions, device=device).T
    with torch.autocast("cuda", dtype=torch.bfloat16) if torch.device(device).type == "cuda" else nullcontext():
        if hasattr(model, "forward_features"):
            return model.lm_head(model.forward_features(ids)[rows, cols]).float()
        return model(ids)[rows, cols].float()


@torch.inference_mode()
def score_batch(model, batch, device):
    """Sum log P(a_j | prompt, a_<j) and check every greedy prediction."""
    sequences, positions, targets = [], [], []
    for i, (prompt, answer) in enumerate(batch):
        sequences.append(prompt + answer[:-1])
        positions.extend((i, len(prompt) - 1 + j) for j in range(len(answer)))
        targets.extend(answer)
    logits = selected_logits(model, sequences, positions, device)
    labels = torch.tensor(targets, device=device)
    logp = -torch.nn.functional.cross_entropy(logits, labels, reduction="none")
    greedy = logits.argmax(-1) == labels
    lengths = [len(a) for _, a in batch]
    sums = torch.stack([x.sum() for x in logp.split(lengths)]).tolist()
    exact = torch.stack([x.all() for x in greedy.split(lengths)]).tolist()
    return list(zip(sums, exact))


@torch.inference_mode()
def greedy_batch(model, tokenizer, prompts, device, cap=96):
    generated = [[] for _ in prompts]
    active = list(range(len(prompts)))
    for _ in range(cap):
        seqs = [prompts[i] + generated[i] for i in active]
        positions = [(j, len(s) - 1) for j, s in enumerate(seqs)]
        tokens = selected_logits(model, seqs, positions, device).argmax(-1).tolist()
        remaining = []
        for i, tok in zip(active, tokens):
            if tok not in (IM_END, tokenizer.eos_token_id):
                generated[i].append(tok)
                remaining.append(i)
        active = remaining
        if not active:
            break
    return [tokenizer.decode(tokens) for tokens in generated]


def final_integer(text):
    match = re.fullmatch(r"(?:Answer:|####)?\s*([+-]?(?:\d+|\d{1,3}(?:,\d{3})+))\.?",
                         text.strip().split("\n")[-1].strip(), re.I)
    return int(match[1].replace(",", "")) if match else None


def evaluate(task, rows, model, tokenizer, device, seed=0, batch_size=8, limit=None, context=512):
    start = perf_counter()
    selected = indices(task, rows, seed, limit)
    kept, jobs, items = [], [], []
    cuts = 0
    for idx in selected:
        row = rows[idx]
        if task == "gsm8k":
            prompt = _encode(tokenizer, "Question: " + row["question"] + SUFFIX_EN + "\n")
            gold = final_integer(row["answer"].rsplit("####", 1)[-1])
            if gold is None:
                raise ValueError("invalid GSM8K gold")
            if len(prompt) + 96 > context:
                cuts += 1
                continue
            jobs.append(prompt)
            items.append((gold, None, None))
        else:
            pairs, gold = choices(task, row)
            encoded, cut = encode_options(tokenizer, pairs, context)
            cuts += cut
            if not encoded or (cut and task in ("mmlu", "arc_easy", "arc_challenge", "piqa")):
                continue
            if cut and task in ("boolq", "siqa"):
                question = "Question: " + pairs[0][0].rsplit("Question: ", 1)[-1]
                if len(_encode(tokenizer, question)) > len(encoded[0][0]):
                    continue
            items.append((gold, len(jobs), [len(a.strip()) for _, a in pairs]))
            jobs.extend(encoded)
        kept.append(idx)

    gsm = task == "gsm8k"
    order = sorted(range(len(jobs)), key=lambda i: len(jobs[i]) if gsm else sum(map(len, jobs[i])))
    results = [None] * len(jobs)
    for offset in range(0, len(order), batch_size):
        chunk = order[offset:offset + batch_size]
        batch = [jobs[i] for i in chunk]
        scores = greedy_batch(model, tokenizer, batch, device) if gsm else score_batch(model, batch, device)
        for i, score in zip(chunk, scores, strict=True):
            results[i] = score

    correct, normalized, subjects = [], [], defaultdict(list)
    for i, (gold, first, lengths) in enumerate(items):
        if gsm:
            hit = final_integer(results[i]) == gold
        elif task == "lambada":
            hit = results[first][1]
        else:
            scores = [results[first + j][0] for j in range(len(lengths))]
            hit = max(range(len(scores)), key=scores.__getitem__) == gold
            normalized.append(max(range(len(scores)), key=lambda j: scores[j] / lengths[j]) == gold)
        correct.append(hit)
        if task == "mmlu":
            subjects[rows[kept[i]]["subject"]].append(hit)

    report = dict(n=len(kept), indices=kept, trimmed=cuts, skipped=len(selected) - len(kept),
                  acc=mean(correct) if correct else None, seconds=perf_counter() - start)
    if task in ("hellaswag", "piqa", "arc_easy", "arc_challenge"):
        report["acc_norm"] = mean(normalized) if normalized else None
    if subjects:
        report["by_subject"] = {k: mean(v) for k, v in subjects.items()}
        report["acc"] = mean(report["by_subject"].values())
    if task == "boolq" and items:
        report["majority"] = max(Counter(x[0] for x in items).values()) / len(items)
    if gsm and items:
        report["format"] = mean(bool(re.fullmatch(r"Answer:\s*[+-]?[\d,]+", s.strip().split("\n")[-1]))
                                and final_integer(s) is not None for s in results)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1) or args.output.exists():
        p.error("use positive sizes and a new output path")
    start = perf_counter()
    model = load_model_for_inference(args.checkpoint, args.config, args.device)
    tokenizer = load_local_tokenizer()
    context = min(512, json.loads(args.config.read_text(encoding="utf-8"))["context_length"])
    report = dict(checkpoint=args.checkpoint, seed=args.seed, context=context, tasks={})
    for task in args.tasks:
        metrics = evaluate(task, dataset(task), model, tokenizer, args.device, args.seed,
                           args.batch_size, args.limit, context)
        metrics["source"] = TASKS[task][:4]
        report["tasks"][task] = metrics
        print(task, metrics["n"], metrics["acc"], metrics.get("acc_norm"), flush=True)
    report["seconds"] = perf_counter() - start
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
