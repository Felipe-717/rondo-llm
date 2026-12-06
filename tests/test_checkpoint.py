import pickle
import random

import pytest
import torch
from torch import nn

from rondo.checkpoint import load_checkpoint, save_checkpoint


def metadata(**overrides):
    result = {
        "metadata_version": 1,
        "architecture_config": {"width": 4, "layers": 2},
        "tokenizer_revision": "tokenizer-abc123",
        "hash_version": 1,
        "fla_revision": "fla-def456",
        "dependency_revisions": {"torch": torch.__version__},
        "dtype": "float32",
        "dataset_identity": {"name": "corpus", "revision": "data-ghi789"},
    }
    result.update(overrides)
    return result


def trainable_parts(width=4):
    model = nn.Linear(width, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2)
    return model, optimizer, scheduler


def test_reordered_optimizer_and_device_mismatch_are_rejected(tmp_path, monkeypatch):
    model, optimizer, _ = trainable_parts()
    path = tmp_path / "checkpoint.pt"
    save_checkpoint(path, model, optimizer, metadata=metadata(), cursor={"step": 0})
    reversed_optimizer = torch.optim.AdamW(list(model.parameters())[::-1])
    with pytest.raises(ValueError, match="parameter order"):
        load_checkpoint(path, model, reversed_optimizer, expected_metadata=metadata())
    monkeypatch.setattr("rondo.checkpoint._device_type", lambda model: "cuda")
    with pytest.raises(ValueError, match="device type"):
        load_checkpoint(path, model, optimizer, expected_metadata=metadata())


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


def test_round_trip_restores_state_rng_scheduler_and_cursor(tmp_path):
    torch.manual_seed(17)
    random.seed(23)
    model, optimizer, scheduler = trainable_parts()
    model(torch.ones(3, 4)).sum().backward()
    optimizer.step()
    scheduler.step()

    checkpoint = tmp_path / "production.pt"
    save_checkpoint(
        checkpoint, model, optimizer, scheduler=scheduler,
        metadata=metadata(), cursor={"epoch": 2, "step": 7, "sample_offset": 28},
    )
    expected_torch = torch.rand(4)
    expected_python = random.random()

    restored, restored_optimizer, restored_scheduler = trainable_parts()
    torch.manual_seed(999)
    random.seed(999)
    cursor = load_checkpoint(
        checkpoint, restored, restored_optimizer,
        scheduler=restored_scheduler, expected_metadata=metadata(),
    )

    assert cursor == {"epoch": 2, "step": 7, "sample_offset": 28}
    assert_nested_equal(model.state_dict(), restored.state_dict())
    assert_nested_equal(optimizer.state_dict(), restored_optimizer.state_dict())
    assert_nested_equal(scheduler.state_dict(), restored_scheduler.state_dict())
    assert torch.equal(torch.rand(4), expected_torch)
    assert random.random() == expected_python


@pytest.mark.parametrize(
    "field",
    [
        "metadata_version", "architecture_config", "tokenizer_revision", "hash_version",
        "fla_revision", "dependency_revisions", "dtype", "dataset_identity",
    ],
)
def test_save_requires_versioned_provenance(tmp_path, field):
    model, optimizer, _ = trainable_parts()
    incomplete = metadata()
    del incomplete[field]
    with pytest.raises(ValueError, match="invalid metadata fields"):
        save_checkpoint(
            tmp_path / "invalid.pt", model, optimizer,
            metadata=incomplete, cursor={"step": 0},
        )


def test_metadata_mismatch_is_rejected_before_model_mutation(tmp_path):
    source, optimizer, _ = trainable_parts()
    checkpoint = tmp_path / "mismatch.pt"
    save_checkpoint(checkpoint, source, optimizer, metadata=metadata(), cursor={"step": 3})

    target, target_optimizer, _ = trainable_parts()
    before = {name: value.clone() for name, value in target.state_dict().items()}
    wrong_metadata = metadata(dataset_identity={"name": "corpus", "revision": "changed"})
    with pytest.raises(ValueError, match="metadata does not match"):
        load_checkpoint(checkpoint, target, target_optimizer, expected_metadata=wrong_metadata)

    assert_nested_equal(before, target.state_dict())


def test_model_shape_mismatch_is_rejected_before_model_mutation(tmp_path):
    source, optimizer, _ = trainable_parts()
    checkpoint = tmp_path / "shape-mismatch.pt"
    save_checkpoint(checkpoint, source, optimizer, metadata=metadata(), cursor={"step": 1})

    target, target_optimizer, _ = trainable_parts(width=5)
    before = {name: value.clone() for name, value in target.state_dict().items()}
    with pytest.raises(ValueError, match="incompatible shape or dtype"):
        load_checkpoint(checkpoint, target, target_optimizer, expected_metadata=metadata())

    assert_nested_equal(before, target.state_dict())


def test_failed_write_keeps_previous_checkpoint(tmp_path, monkeypatch):
    model, optimizer, _ = trainable_parts()
    checkpoint = tmp_path / "atomic.pt"
    save_checkpoint(checkpoint, model, optimizer, metadata=metadata(), cursor={"step": 0})
    previous = checkpoint.read_bytes()

    def fail_save(*_args, **_kwargs):
        raise OSError("simulated interrupted write")

    monkeypatch.setattr(torch, "save", fail_save)
    with pytest.raises(OSError, match="interrupted"):
        save_checkpoint(checkpoint, model, optimizer, metadata=metadata(), cursor={"step": 1})

    assert checkpoint.read_bytes() == previous
    assert list(tmp_path.iterdir()) == [checkpoint]


def _unexpected_pickle_side_effect(path):
    with open(path, "w", encoding="utf-8") as output:
        output.write("executed")


def test_loading_rejects_arbitrary_pickle(tmp_path):
    class UnsafePayload:
        def __reduce__(self):
            return _unexpected_pickle_side_effect, (str(tmp_path / "executed"),)

    checkpoint = tmp_path / "untrusted.pt"
    torch.save(UnsafePayload(), checkpoint)
    model, optimizer, _ = trainable_parts()

    with pytest.raises(pickle.UnpicklingError):
        load_checkpoint(checkpoint, model, optimizer, expected_metadata=metadata())
    assert not (tmp_path / "executed").exists()
