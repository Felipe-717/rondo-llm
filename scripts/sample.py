"""Generate text from a compatible Rondo checkpoint."""

import argparse
import json
import sys
from pathlib import Path

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rondo.chat import IM_END, encode_prompt
from rondo.data import load_local_tokenizer
from rondo.inference import load_model_for_inference


@torch.no_grad()
def sample_tokens(model, input_ids, context_length, max_new_tokens, temperature, top_k, stop_ids, device,
                  *, loops=None, repetition_penalty=1.0, include_stop=False, logps=None):
    if not 1 <= repetition_penalty < float("inf"):
        raise ValueError("repetition penalty must be finite and >= 1")
    if not input_ids or context_length < 1 or max_new_tokens < 0 or temperature < 0 or top_k < 1:
        raise ValueError("invalid sampling parameters")
    sequence = list(input_ids)
    generated = []
    kwargs = {"last_only": True} if hasattr(model, "forward_features") else {}
    if loops is not None:
        kwargs["loops"] = loops
    for _ in range(max_new_tokens):
        inputs = torch.tensor([sequence[-context_length:]], dtype=torch.long, device=device)
        if torch.device(device).type == "cuda":
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(inputs, **kwargs)[0, -1].float()
        else:
            logits = model(inputs, **kwargs)[0, -1].float()
        if repetition_penalty != 1 and generated:
            seen = list(set(generated))
            logits = logits.clone()
            scores = logits[seen]
            logits[seen] = torch.where(scores < 0, scores * repetition_penalty, scores / repetition_penalty)
        if temperature == 0:
            token = int(logits.argmax().item())
        elif logps is not None:
            if top_k < logits.numel():
                raise ValueError("rollouts require full vocabulary sampling")
            scores = torch.log_softmax(logits / temperature, dim=-1)
            token = int(torch.multinomial(scores.exp(), 1).item())
            logps.append(scores[token].clone())
        else:
            values, indices = torch.topk(logits / temperature, min(top_k, logits.numel()))
            token = int(indices[torch.multinomial(torch.softmax(values, dim=-1), 1)].item())
        if token in stop_ids:
            if include_stop:
                generated.append(token)
            break
        generated.append(token)
        sequence.append(token)
    return generated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prompt")
    group.add_argument("--prompts-file")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output")
    parser.add_argument("--chat", action="store_true")
    parser.add_argument("--loops", type=int, help="inference depth, from 1 to the configured number of loops")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model_for_inference(args.checkpoint, args.config, device)
    tokenizer = load_local_tokenizer()
    prompts = [args.prompt] if args.prompt is not None else Path(args.prompts_file).read_text(encoding="utf-8").splitlines()
    torch.manual_seed(args.seed)
    output = Path(args.output).open("w", encoding="utf-8") if args.output else None
    try:
        for prompt in prompts:
            if not prompt.strip():
                continue
            ids = encode_prompt(tokenizer, [{"role": "user", "content": prompt}]) if args.chat else tokenizer.encode(prompt, add_special_tokens=False)
            stop = {tokenizer.eos_token_id}
            if args.chat:
                stop.add(IM_END)
            tokens = sample_tokens(model, ids, config["context_length"], args.max_new_tokens,
                                   args.temperature, args.top_k, stop, device, loops=args.loops,
                                   repetition_penalty=args.repetition_penalty)
            record = {"prompt": prompt, "completion": tokenizer.decode(tokens), "tokens": tokens,
                      "loops": args.loops if args.loops is not None else config["loops"],
                      "seed": args.seed, "temperature": args.temperature, "top_k": args.top_k}
            print(json.dumps(record, ensure_ascii=False))
            if output:
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
    finally:
        if output:
            output.close()


if __name__ == "__main__":
    main()
