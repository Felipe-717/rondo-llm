"""Run a tiny synthetic train, resume, validation and generation check."""

import argparse
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

from rondo.generation import generate
from scripts.train_local import (
    BATCH_SIZE, SEQUENCE_LENGTH, VOCAB_SIZE, build_model, load_checkpoint,
    make_synthetic_dataset, save_checkpoint, seed_everything, train_steps,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    seed_everything(7)
    model = build_model().to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    dataset = make_synthetic_dataset(7)
    validation = make_synthetic_dataset(8).to(args.device)
    with tempfile.TemporaryDirectory() as directory:
        checkpoint = Path(directory) / "smoke.pt"
        step, first = train_steps(model, optimizer, dataset, steps=4, device=args.device)
        save_checkpoint(checkpoint, model, optimizer, step=step, dataset=dataset, device=args.device)
        restored = build_model().to(args.device)
        resumed_optimizer = torch.optim.AdamW(restored.parameters(), lr=1e-3)
        step, resumed_data = load_checkpoint(checkpoint, restored, resumed_optimizer, device=args.device)
        step, second = train_steps(restored, resumed_optimizer, resumed_data, steps=3,
                                   start_step=step, device=args.device)
        restored.eval()
        with torch.no_grad():
            logits = restored(validation[:, :-1])
            validation_loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE),
                                              validation[:, 1:].reshape(-1))
        prompt = validation[:1, :3]
        output = generate(restored, prompt, 4)
        if not torch.isfinite(validation_loss) or not all(torch.isfinite(torch.tensor(first + second))):
            raise RuntimeError("non-finite loss")
        print(f"device={args.device} steps={step} training_tokens={step * BATCH_SIZE * SEQUENCE_LENGTH}")
        print(f"train_loss_first={first[0]:.4f} train_loss_last={second[-1]:.4f}")
        print(f"validation_loss={validation_loss.item():.4f} prompt={prompt.tolist()} generated={output.tolist()}")
        print("checkpoint=save and reload passed")


if __name__ == "__main__":
    main()
