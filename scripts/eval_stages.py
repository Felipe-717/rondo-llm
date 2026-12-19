"""Compare ChatML checkpoints with fixed questions and anonymous completions."""

import argparse
from decimal import Decimal
import json
from pathlib import Path
import random
import re

import torch

from rondo.chat import IM_END, encode_conversation, encode_prompt
from rondo.data import load_local_tokenizer
from rondo.inference import load_model_for_inference
from scripts.sample import sample_tokens
from scripts.sft import batch_response_logp, read_examples

PROMPTS = Path(__file__).with_name("eval_prompts.jsonl")
PROMPTS_EN = PROMPTS.with_name("eval_prompts_en.jsonl")
SUFFIX_EN = ' End with "Answer:" and the number.'
FINAL = re.compile(r"((?:Respuesta|Answer)\s*:\s*)?([+-]?\d+(?:[.,]\d+)?)\.?", re.I)


def extract_answer(text):
    """Only accept a complete final line, never an intermediate calculation."""
    line = text.strip().split("\n")[-1].strip()
    thousands = re.fullmatch(r"Answer\s*:\s*([+-]?\d{1,3}(?:,\d{3})+)\.?", line, re.I)
    if thousands:
        return Decimal(thousands[1].replace(",", "")), True
    match = FINAL.fullmatch(line)
    if not match:
        return None, False
    return Decimal(match[2].replace(",", ".")), bool(match[1])


def repeated(tokens, n=4):
    grams = [tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]
    return len(set(grams)) < len(grams)


@torch.no_grad()
def evaluate(args):
    english = getattr(args, "lang", "es") == "en"
    rows = read_examples(args.prompts or (PROMPTS_EN if english else PROMPTS))
    chats = read_examples(args.validation or PROMPTS.with_name("eval_chat_en.jsonl" if english else "eval_chat.jsonl"))
    if args.output.exists():
        raise FileExistsError(args.output)
    context = json.loads(Path(args.config).read_text(encoding="utf-8"))["context_length"]
    tokenizer = load_local_tokenizer()
    refs = [encode_conversation(tokenizer, row["messages"], context + 1) for row in chats]
    if any(not ref or len(ref[0]) > context for ref in refs):
        raise ValueError("invalid or over-context validation chat")
    if not 0 < args.temperature < float("inf") or args.max_new_tokens < 1:
        raise ValueError("positive temperature and token cap required")
    summary, blind = [], []
    for stage, path in args.checkpoint:
        model = load_model_for_inference(path, args.config, args.device)
        nll = -sum(batch_response_logp(model, [ref], args.device)[0].item() for ref in refs)
        nll /= sum(sum(x != -100 for x in labels[1:]) for _, labels in refs)
        for temp in (0, args.temperature):
            results = []
            for i, row in enumerate(rows):
                ids = encode_prompt(tokenizer, [{"role": "user", "content": row["prompt"]}])
                if len(ids) >= context:
                    raise ValueError("prompt exceeds context")
                torch.manual_seed(args.seed + i)
                tokens = sample_tokens(model, ids, context, min(context - len(ids), args.max_new_tokens),
                                       temp, args.top_k, {IM_END, tokenizer.eos_token_id}, args.device,
                                       repetition_penalty=args.repetition_penalty)
                text = tokenizer.decode(tokens)
                correct = extract_answer(text)[0] == Decimal(str(row["answer"]))
                results.append((row["kind"], correct, repeated(tokens), len(tokens)))
                blind.append((stage, {"prompt": row["prompt"], "temperature": temp, "completion": text}))
            n = len(rows)
            metrics = {"stage": stage, "temperature": temp, "chat_nll": nll, "questions": n,
                       "accuracy": sum(r[1] for r in results) / n,
                       "repetition": sum(r[2] for r in results) / n,
                       "mean_length": sum(r[3] for r in results) / n}
            for kind in sorted({r[0] for r in results}):
                scores = [r[1] for r in results if r[0] == kind]
                metrics[kind + "_accuracy"] = sum(scores) / len(scores)
            summary.append(metrics)
        del model
    random.Random(args.seed).shuffle(blind)
    args.output.mkdir(parents=True, exist_ok=False)
    key = {}
    with (args.output / "blind.jsonl").open("x", encoding="utf-8", newline="\n") as out:
        for i, (stage, row) in enumerate(blind):
            key[i] = stage
            out.write(json.dumps({"id": i, **row}, ensure_ascii=False) + "\n")
    for name, data in (("key", key), ("metrics", summary)):
        (args.output / f"{name}.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n",
                                                  encoding="utf-8", newline="\n")
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", nargs=2, action="append", metavar=("STAGE", "PATH"), required=True)
    p.add_argument("--lang", choices=("es", "en"), default="es")
    p.add_argument("--prompts")
    p.add_argument("--validation")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--repetition-penalty", type=float, default=1.0)
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    print(json.dumps(evaluate(p.parse_args()), indent=2))


if __name__ == "__main__":
    main()
