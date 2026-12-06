"""Evaluate prepared validation data with a tiny local reference checkpoint.

Run: python -m scripts.evaluate_data DATASET CHECKPOINT [--context-length 8]
This diagnostic uses train_local checkpoints and their 16-token vocabulary.
Windows reset context, overlap by one token, and never cross documents.
"""

import argparse
import torch
import torch.nn.functional as F

from rondo.data import TokenizedDataset
from scripts.train_local import CHECKPOINT_VERSION, VOCAB_SIZE, build_model


def evaluate(model, dataset, *, context_length, vocab_size, device="cpu"):
    """Return mean next-token loss, scored tokens, and documents without targets."""
    if type(context_length) is not int or context_length < 1:
        raise ValueError("context_length must be a positive integer")
    total_loss = 0.0
    tokens = skipped = 0
    model.eval()
    with torch.inference_mode():
        for record, _ in dataset.iter_documents():
            ids = record["input_ids"]
            if any(token >= vocab_size for token in ids):
                raise ValueError(f"dataset token ID exceeds model vocabulary ({vocab_size})")
            if len(ids) < 2:
                skipped += 1
                continue
            for start in range(0, len(ids) - 1, context_length):
                window = torch.tensor(ids[start:start + context_length + 1], device=device)
                logits = model(window[:-1].unsqueeze(0))
                loss = F.cross_entropy(logits.reshape(-1, vocab_size).float(), window[1:], reduction="sum")
                if not torch.isfinite(loss):
                    raise ValueError("non-finite validation loss")
                total_loss += loss.item()
                tokens += len(window) - 1
    if not tokens:
        raise ValueError("validation split has no next-token targets")
    return {"loss": total_loss / tokens, "tokens": tokens, "skipped_documents": skipped}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", help="prepared dataset directory")
    parser.add_argument("checkpoint", help="checkpoint from scripts.train_local")
    parser.add_argument("--context-length", type=int, default=8)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.context_length < 1:
        parser.error("--context-length must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    dataset = TokenizedDataset(args.dataset, "validation")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if (not isinstance(checkpoint, dict) or type(checkpoint.get("version")) is not int
            or checkpoint["version"] != CHECKPOINT_VERSION or not isinstance(checkpoint.get("model"), dict)):
        raise ValueError("expected a local reference training checkpoint")
    model = build_model().to(args.device)
    model.load_state_dict(checkpoint["model"], strict=True)
    result = evaluate(model, dataset, context_length=args.context_length,
                      vocab_size=VOCAB_SIZE, device=args.device)
    print(f"validation_loss={result['loss']:.6f} tokens={result['tokens']} "
          f"skipped_documents={result['skipped_documents']} context_length={args.context_length}")


if __name__ == "__main__":
    main()
