import copy
import json
import sys
import types

import pytest
import torch
from torch import nn

from scripts import smoke_fla


class FakeFLAGDN(nn.Module):
    """CPU stand-in for wiring checks, not an FLA parity implementation."""

    def __init__(self, width, heads):
        super().__init__()
        self.projection = nn.Linear(width, width)

    def forward(self, x):
        return self.projection(x)


def test_synthetic_smoke_saves_and_resumes_on_cpu(monkeypatch, tmp_path, capsys):
    monkeypatch.setitem(sys.modules, "rondo.fla_gdn", types.SimpleNamespace(FLAGDN=FakeFLAGDN))
    config = dict(vocab_size=19, width=8, n_heads=2, loops=1, context_length=3,
                  bigram_buckets=7, trigram_buckets=11, memory_dim=4)
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    existing = tmp_path / "smoke.pt"
    existing.write_bytes(b"keep")
    original_load = smoke_fla.load_checkpoint
    original_save = smoke_fla.save_checkpoint
    restored = []
    updates = []
    saved_metadata = []
    original_step = torch.optim.AdamW.step

    def checked_step(optimizer, *args, **kwargs):
        result = original_step(optimizer, *args, **kwargs)
        updates.append((
            [parameter.detach().clone() for group in optimizer.param_groups for parameter in group["params"]],
            copy.deepcopy(optimizer.state_dict()),
        ))
        return result

    def checked_load(path, model, optimizer, **kwargs):
        cursor = original_load(path, model, optimizer, **kwargs)
        restored.append((cursor, bool(optimizer.state)))
        return cursor

    def checked_save(path, model, optimizer, **kwargs):
        saved_metadata.append(kwargs["metadata"])
        return original_save(path, model, optimizer, **kwargs)

    monkeypatch.setattr(smoke_fla, "load_checkpoint", checked_load)
    monkeypatch.setattr(smoke_fla, "save_checkpoint", checked_save)
    monkeypatch.setattr(torch.optim.AdamW, "step", checked_step)
    monkeypatch.setattr(sys, "argv", ["smoke_fla", "--device", "cpu", "--config", str(config_path)])
    smoke_fla.main()
    output = capsys.readouterr().out
    assert restored == [({"step": 1}, True)]
    assert len(updates) == 3
    for expected, actual in zip(updates[1][0], updates[2][0]):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    expected_state, actual_state = updates[1][1], updates[2][1]
    assert expected_state["param_groups"] == actual_state["param_groups"]
    assert expected_state["state"].keys() == actual_state["state"].keys()
    for key, expected in expected_state["state"].items():
        for name, value in expected.items():
            torch.testing.assert_close(actual_state["state"][key][name], value, rtol=0, atol=0)
    assert "training_tokens=6" in output
    assert "precision=fp32 sequence_length=3" in output
    assert saved_metadata[0]["dtype"] == "float32"
    assert "validation_loss=" in output
    assert "reference_tokens=3" in output
    assert "generated_tokens=" in output
    assert "peak_vram_bytes=n/a" in output
    assert "checkpoint=save and resume passed" in output
    assert existing.read_bytes() == b"keep"


def test_bf16_autocast_and_metadata_on_cpu(monkeypatch, tmp_path, capsys):
    monkeypatch.setitem(sys.modules, "rondo.fla_gdn", types.SimpleNamespace(FLAGDN=FakeFLAGDN))
    config = dict(vocab_size=19, width=8, n_heads=2, loops=1, context_length=4,
                  bigram_buckets=7, trigram_buckets=11, memory_dim=4)
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    observed_dtypes = []
    saved_metadata = []
    original_forward = FakeFLAGDN.forward
    original_save = smoke_fla.save_checkpoint

    def checked_forward(module, x):
        output = original_forward(module, x)
        observed_dtypes.append(output.dtype)
        return output

    def checked_save(path, model, optimizer, **kwargs):
        saved_metadata.append(kwargs["metadata"])
        return original_save(path, model, optimizer, **kwargs)

    monkeypatch.setattr(FakeFLAGDN, "forward", checked_forward)
    monkeypatch.setattr(smoke_fla, "save_checkpoint", checked_save)
    monkeypatch.setattr(sys, "argv", [
        "smoke_fla", "--device", "cpu", "--precision", "bf16",
        "--sequence-length", "2", "--config", str(config_path),
    ])
    smoke_fla.main()

    output = capsys.readouterr().out
    assert "precision=bf16 sequence_length=2" in output
    assert "training_tokens=4" in output
    assert saved_metadata[0]["dtype"] == "bfloat16"
    assert torch.bfloat16 in observed_dtypes


def test_sequence_length_cannot_exceed_config_context(monkeypatch, tmp_path):
    config = dict(vocab_size=19, width=8, n_heads=2, loops=1, context_length=3,
                  bigram_buckets=7, trigram_buckets=11, memory_dim=4)
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [
        "smoke_fla", "--device", "cpu", "--sequence-length", "4", "--config", str(config_path),
    ])
    with pytest.raises(SystemExit):
        smoke_fla.main()


def test_cuda_bf16_requires_native_gpu_support(monkeypatch):
    support_checks = []
    monkeypatch.setattr(sys, "argv", ["smoke_fla", "--device", "cuda", "--precision", "bf16"])
    monkeypatch.setattr(smoke_fla.torch.cuda, "is_available", lambda: True)

    def unsupported(*, including_emulation):
        support_checks.append(including_emulation)
        return False

    monkeypatch.setattr(smoke_fla.torch.cuda, "is_bf16_supported", unsupported)
    with pytest.raises(SystemExit):
        smoke_fla.main()
    assert support_checks == [False]


def test_resume_rejects_changed_rng(monkeypatch):
    monkeypatch.setitem(sys.modules, "rondo.fla_gdn", types.SimpleNamespace(FLAGDN=FakeFLAGDN))
    monkeypatch.setattr(sys, "argv", ["smoke_fla", "--device", "cpu"])
    original_load = smoke_fla.load_checkpoint

    def broken_load(*args, **kwargs):
        cursor = original_load(*args, **kwargs)
        torch.manual_seed(999)
        return cursor

    monkeypatch.setattr(smoke_fla, "load_checkpoint", broken_load)
    with pytest.raises(RuntimeError, match="continuation does not match"):
        smoke_fla.main()


def test_resume_rejects_missing_optimizer_history(monkeypatch):
    monkeypatch.setitem(sys.modules, "rondo.fla_gdn", types.SimpleNamespace(FLAGDN=FakeFLAGDN))
    monkeypatch.setattr(sys, "argv", ["smoke_fla", "--device", "cpu"])
    original_load = smoke_fla.load_checkpoint

    def broken_load(path, model, optimizer, **kwargs):
        cursor = original_load(path, model, optimizer, **kwargs)
        optimizer.state.clear()
        return cursor

    monkeypatch.setattr(smoke_fla, "load_checkpoint", broken_load)
    with pytest.raises(RuntimeError, match="continuation does not match"):
        smoke_fla.main()


def test_nonfinite_training_loss_is_rejected(monkeypatch):
    monkeypatch.setitem(sys.modules, "rondo.fla_gdn", types.SimpleNamespace(FLAGDN=FakeFLAGDN))
    monkeypatch.setattr(sys, "argv", ["smoke_fla", "--device", "cpu"])
    monkeypatch.setattr(smoke_fla.F, "cross_entropy", lambda *args: torch.tensor(float("nan")))
    with pytest.raises(RuntimeError, match="non-finite training loss"):
        smoke_fla.main()
