"""Train the tiny Rondo reference model on a reproducible synthetic dataset."""

import argparse
import os
import random
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import torch.nn.functional as F

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rondo.gdn import ReferenceGDN
from rondo.memory import HashedNgramMemory
from rondo.model import RondoLM


VOCAB_SIZE = 16
SEQUENCE_LENGTH = 8
DATASET_SIZE = 32
BATCH_SIZE = 4
CHECKPOINT_VERSION = 1


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


def make_synthetic_dataset(seed: int = 0) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randint(
        VOCAB_SIZE,
        (DATASET_SIZE, SEQUENCE_LENGTH + 1),
        generator=generator,
    )


def build_model() -> RondoLM:
    width, heads = 8, 2
    return RondoLM(
        VOCAB_SIZE,
        width,
        heads,
        gdn_modules=[ReferenceGDN(width, heads) for _ in range(6)],
        memory=HashedNgramMemory(width, 32, 32),
        loops=2,
    )


def train_steps(
    model: RondoLM,
    optimizer: torch.optim.Optimizer,
    dataset: torch.Tensor,
    *,
    steps: int,
    start_step: int = 0,
    device: torch.device | str = "cpu",
) -> tuple[int, list[float]]:
    device = torch.device(device)
    model.train()
    losses = []
    for _ in range(steps):
        indices = torch.randint(len(dataset), (BATCH_SIZE,))
        batch = dataset.index_select(0, indices).to(device)
        logits = model(batch[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), batch[:, 1:].reshape(-1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return start_step + steps, losses


def save_checkpoint(
    path: str | Path,
    model: RondoLM,
    optimizer: torch.optim.Optimizer,
    *,
    step: int,
    dataset: torch.Tensor,
    device: torch.device | str = "cpu",
) -> None:
    path = Path(path)
    device = torch.device(device)
    checkpoint = {
        "version": CHECKPOINT_VERSION,
        "step": step,
        "device": str(device),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "dataset": dataset.cpu(),
        "cpu_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        "python_rng_state": random.getstate(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_path = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        with open(temp_path, "wb") as checkpoint_file:
            torch.save(checkpoint, checkpoint_file)
            checkpoint_file.flush()
            os.fsync(checkpoint_file.fileno())
        os.replace(temp_path, path)
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)


def load_checkpoint(
    path: str | Path,
    model: RondoLM,
    optimizer: torch.optim.Optimizer,
    *,
    device: torch.device | str = "cpu",
) -> tuple[int, torch.Tensor]:
    device = torch.device(device)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    required = {
        "version", "step", "device", "model", "optimizer", "dataset",
        "cpu_rng_state", "cuda_rng_state", "python_rng_state",
    }
    if not isinstance(checkpoint, dict) or not required.issubset(checkpoint):
        raise ValueError("incomplete training checkpoint")
    if checkpoint["version"] != CHECKPOINT_VERSION:
        raise ValueError("unsupported training checkpoint version")
    if checkpoint["device"] != str(device):
        raise ValueError(f"checkpoint device {checkpoint['device']} does not match {device}")
    if not isinstance(checkpoint["step"], int) or checkpoint["step"] < 0:
        raise ValueError("invalid training step in checkpoint")
    dataset = checkpoint["dataset"]
    if not isinstance(dataset, torch.Tensor) or dataset.ndim != 2 or dataset.dtype != torch.long:
        raise ValueError("invalid synthetic dataset in checkpoint")

    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    torch.set_rng_state(checkpoint["cpu_rng_state"])
    random.setstate(checkpoint["python_rng_state"])
    if device.type == "cuda":
        if not torch.cuda.is_available() or checkpoint["cuda_rng_state"] is None:
            raise ValueError("checkpoint requires CUDA RNG state")
        torch.cuda.set_rng_state(checkpoint["cuda_rng_state"], device)
    return checkpoint["step"], dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=20, help="total optimizer steps")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/local-synthetic.pt"))
    parser.add_argument("--resume", action="store_true", help="resume from --checkpoint")
    args = parser.parse_args()
    if args.steps < 0:
        parser.error("--steps must be nonnegative")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    if not args.resume and args.checkpoint.exists():
        parser.error("checkpoint already exists; use --resume or choose a new path")

    seed_everything(args.seed)
    device = torch.device(args.device)
    model = build_model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    if args.resume:
        step, dataset = load_checkpoint(args.checkpoint, model, optimizer, device=device)
    else:
        step, dataset = 0, make_synthetic_dataset(args.seed)
    if args.steps < step:
        parser.error("--steps cannot be less than the checkpoint step")

    step, losses = train_steps(
        model, optimizer, dataset, steps=args.steps - step, start_step=step, device=device
    )
    save_checkpoint(args.checkpoint, model, optimizer, step=step, dataset=dataset, device=device)
    if losses:
        print(f"step={step} loss={losses[-1]:.6f}")
    print(f"checkpoint={args.checkpoint}")


if __name__ == "__main__":
    main()
