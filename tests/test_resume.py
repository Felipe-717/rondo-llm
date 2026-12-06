import random

import pytest
import torch

from scripts.train_local import (
    build_model,
    load_checkpoint,
    make_synthetic_dataset,
    save_checkpoint,
    seed_everything,
    train_steps,
)


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def make_run(device="cpu"):
    seed_everything(23)
    model = build_model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    dataset = make_synthetic_dataset(seed=41)
    return model, optimizer, dataset


def assert_nested_equal(left, right):
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_nested_equal(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for left_item, right_item in zip(left, right):
            assert_nested_equal(left_item, right_item)
    else:
        assert left == right


@pytest.mark.parametrize("device", DEVICES)
def test_interrupted_training_matches_uninterrupted(tmp_path, device):
    total_steps, split = 6, 3
    full_model, full_optimizer, full_data = make_run(device)
    full_step, full_losses = train_steps(
        full_model, full_optimizer, full_data, steps=total_steps, device=device
    )
    full_rng = (
        torch.get_rng_state(),
        torch.cuda.get_rng_state(device) if device == "cuda" else None,
        random.getstate(),
    )

    partial_model, partial_optimizer, partial_data = make_run(device)
    partial_step, partial_losses = train_steps(
        partial_model, partial_optimizer, partial_data, steps=split, device=device
    )
    checkpoint = tmp_path / "resume.pt"
    save_checkpoint(
        checkpoint, partial_model, partial_optimizer,
        step=partial_step, dataset=partial_data, device=device,
    )

    resumed_model, resumed_optimizer, _ = make_run(device)
    resumed_step, resumed_data = load_checkpoint(
        checkpoint, resumed_model, resumed_optimizer, device=device
    )
    resumed_step, resumed_losses = train_steps(
        resumed_model,
        resumed_optimizer,
        resumed_data,
        steps=total_steps - resumed_step,
        start_step=resumed_step,
        device=device,
    )

    assert full_step == resumed_step == total_steps
    assert full_losses[:split] == partial_losses
    assert full_losses[split:] == resumed_losses
    assert torch.equal(full_data, resumed_data)
    assert torch.equal(full_rng[0], torch.get_rng_state())
    if device == "cuda":
        assert torch.equal(full_rng[1], torch.cuda.get_rng_state(device))
    assert full_rng[2] == random.getstate()
    assert_nested_equal(full_model.state_dict(), resumed_model.state_dict())
    assert_nested_equal(full_optimizer.state_dict(), resumed_optimizer.state_dict())


def test_checkpoint_save_keeps_previous_file_on_write_failure(tmp_path, monkeypatch):
    model, optimizer, dataset = make_run()
    checkpoint = tmp_path / "resume.pt"
    save_checkpoint(checkpoint, model, optimizer, step=0, dataset=dataset)
    original = checkpoint.read_bytes()

    def fail_save(*_args, **_kwargs):
        raise OSError("simulated interrupted write")

    monkeypatch.setattr(torch, "save", fail_save)
    with pytest.raises(OSError, match="interrupted"):
        save_checkpoint(checkpoint, model, optimizer, step=1, dataset=dataset)

    assert checkpoint.read_bytes() == original
    assert list(tmp_path.iterdir()) == [checkpoint]


def test_incomplete_checkpoint_is_rejected(tmp_path):
    checkpoint = tmp_path / "incomplete.pt"
    torch.save({"step": 1}, checkpoint)
    model, optimizer, _ = make_run()
    with pytest.raises(ValueError, match="incomplete"):
        load_checkpoint(checkpoint, model, optimizer)
