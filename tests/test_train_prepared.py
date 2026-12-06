import json
import os

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from rondo.data import TokenizedDataset, prepare_jsonl
from rondo.mix import PRIMARY, SECONDARY
import scripts.train_prepared as trainer
from scripts.train_prepared import (
    compute_window_loss,
    require_native_cuda_bf16,
    train_prepared,
)
from rondo.fla_gdn import FLA_VERSION

_REAL_PACKAGE_VERSION = trainer.importlib.metadata.version


CONFIG = {
    "vocab_size": 9,
    "width": 4,
    "n_heads": 2,
    "loops": 1,
    "context_length": 2,
    "bigram_buckets": 8,
    "trigram_buckets": 8,
    "memory_dim": 2,
}


class FakeTokenizer:
    def encode(self, text, *, add_special_tokens):
        assert add_special_tokens is False
        return [ord(character) - ord("a") + 1 for character in text]


class TinyLM(nn.Module):
    def __init__(self, vocab_size, width, raise_on_call=None):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, width)
        self.hidden = nn.Linear(width, width, bias=False)
        self.lm_head = nn.Linear(width, vocab_size, bias=False)
        self.raise_on_call = raise_on_call
        self.forward_calls = 0
        self.seen = []

    def forward(self, input_ids):
        self.forward_calls += 1
        if self.forward_calls == self.raise_on_call:
            raise KeyboardInterrupt
        self.seen.append(input_ids.detach().cpu().tolist()[0])
        return self.lm_head(torch.tanh(self.hidden(self.embedding(input_ids))))


class _InfiniteGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits):
        return logits

    @staticmethod
    def backward(ctx, gradient):
        return torch.full_like(gradient, float("inf"))


class NonFiniteGradientLM(TinyLM):
    def forward(self, input_ids):
        return _InfiniteGradient.apply(super().forward(input_ids))


@pytest.fixture(autouse=True)
def _mock_backend_metadata(monkeypatch):
    monkeypatch.setenv("TRITON_F32_DEFAULT", "ieee")
    monkeypatch.setattr(trainer.importlib.metadata, "version", lambda package: "test-triton-3.2")


def _write_jsonl(path, texts):
    path.write_text("".join(json.dumps({"text": text}) + "\n" for text in texts), encoding="utf-8")


def _prepared(tmp_path, train_texts=("abcdef", "gh"), config=CONFIG):
    train, validation = tmp_path / "train.jsonl", tmp_path / "validation.jsonl"
    _write_jsonl(train, train_texts)
    _write_jsonl(validation, ["i"])
    output = tmp_path / "prepared"
    prepare_jsonl(
        output,
        train_input=train,
        validation_input=validation,
        tokenizer=FakeTokenizer(),
        tokenizer_name="tests/fake",
        tokenizer_revision="test-v1",
    )
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    return output / "manifest.json", config_path


def _factory(*, interrupt_first=None):
    models = []

    def create(config):
        fail_on = interrupt_first[0] if interrupt_first and interrupt_first[0] else None
        if interrupt_first and interrupt_first[0]:
            interrupt_first[0] = None
        model = TinyLM(config["vocab_size"], config["width"], fail_on)
        models.append(model)
        return model

    return create, models


def _enable_fake_muon(monkeypatch):
    calls = []

    def fake_muon(parameters, *, lr, weight_decay):
        calls.append(True)
        return torch.optim.SGD(parameters, lr=lr, weight_decay=weight_decay, momentum=0.9)

    monkeypatch.setattr(torch.optim, "Muon", fake_muon, raising=False)
    return calls


def _train_args(manifest, config, checkpoint, **kwargs):
    return train_prepared(
        config,
        manifest,
        checkpoint,
        total_steps=4,
        warmup_steps=1,
        decay_steps=1,
        checkpoint_every=1,
        device="cpu",
        seed=kwargs.pop("seed", 17),
        model_factory=kwargs.pop("model_factory"),
        **kwargs,
    )


def test_window_loss_matches_reference_cross_entropy(tmp_path):
    manifest, _ = _prepared(tmp_path)
    del manifest
    torch.manual_seed(17)
    model = TinyLM(CONFIG["vocab_size"], CONFIG["width"])
    window = {"input_ids": [1, 2], "target_ids": [2, 3]}
    logits = model(torch.tensor([window["input_ids"]]))
    expected = F.cross_entropy(logits.float().reshape(-1, CONFIG["vocab_size"]),
                               torch.tensor(window["target_ids"]))

    actual = compute_window_loss(model, window, "cpu")

    assert actual.item() == pytest.approx(expected.item())


def test_interrupted_resume_restores_exact_windows_and_weights(tmp_path, monkeypatch):
    muon_calls = _enable_fake_muon(monkeypatch)
    manifest, config = _prepared(tmp_path)
    dataset = TokenizedDataset(manifest.parent, "train")
    windows = list(dataset.iter_windows(CONFIG["context_length"]))
    expected_inputs = [window["input_ids"] for window, _ in windows]
    torch.manual_seed(17)
    reference_factory, _ = _factory()
    reference_model = reference_factory(CONFIG)
    expected_first_loss = compute_window_loss(reference_model, windows[0][0], "cpu").item()

    full_factory, full_models = _factory()
    full_checkpoint = tmp_path / "full.pt"
    full_result = _train_args(
        manifest, config, full_checkpoint, model_factory=full_factory,
    )

    interrupted_factory, interrupted_models = _factory(interrupt_first=[3])
    resume_checkpoint = tmp_path / "resume.pt"
    with pytest.raises(KeyboardInterrupt):
        _train_args(manifest, config, resume_checkpoint, model_factory=interrupted_factory)
    saved = torch.load(resume_checkpoint, map_location="cpu", weights_only=True)
    assert saved["cursor"] == {
        "step": 2, "data_cursor": windows[1][1], "trained_tokens": 4,
    }

    resumed_factory, resumed_models = _factory()
    resumed_result = _train_args(
        manifest, config, resume_checkpoint,
        model_factory=resumed_factory,
        resume=True,
    )

    assert full_result["last_loss"] == pytest.approx(resumed_result["last_loss"])
    assert expected_first_loss > 0
    assert "losses" not in full_result
    assert [item for model in full_models for item in model.seen] == expected_inputs
    assert [item for model in interrupted_models + resumed_models for item in model.seen] == expected_inputs
    assert resumed_result["step"] == full_result["step"] == len(windows)
    assert resumed_result["trained_tokens"] == full_result["trained_tokens"] == sum(
        len(window["target_ids"]) for window, _ in windows
    )
    for name, tensor in full_models[0].state_dict().items():
        assert torch.equal(tensor, resumed_models[0].state_dict()[name])
    assert muon_calls


def test_dataset_exhaustion_saves_and_stops_without_repeating(tmp_path, monkeypatch):
    _enable_fake_muon(monkeypatch)
    manifest, config = _prepared(tmp_path)
    dataset = TokenizedDataset(manifest.parent, "train")
    windows = list(dataset.iter_windows(CONFIG["context_length"]))
    model_factory, models = _factory()
    checkpoint = tmp_path / "exhausted.pt"

    result = train_prepared(
        config,
        manifest,
        checkpoint,
        total_steps=8,
        warmup_steps=1,
        decay_steps=2,
        checkpoint_every=2,
        device="cpu",
        model_factory=model_factory,
    )

    assert result["stop_reason"] == "dataset_exhausted"
    assert result["step"] == len(windows)
    expected_tokens = sum(len(window["target_ids"]) for window, _ in windows)
    assert result["trained_tokens"] == expected_tokens
    assert models[0].seen == [window["input_ids"] for window, _ in windows]
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert saved["cursor"] == {
        "step": len(windows), "data_cursor": windows[-1][1], "trained_tokens": expected_tokens,
    }
    revisions = saved["metadata"]["dependency_revisions"]
    assert revisions["triton"] == "test-triton-3.2"
    assert revisions["TRITON_F32_DEFAULT"] == "ieee"
    assert "torch_cuda_build" in revisions
    assert saved["metadata"]["architecture_config"]["training"]["grad_clip"] == 1.0
    assert saved["metadata"]["architecture_config"]["training"]["seed"] == 0


@pytest.mark.parametrize("mismatch", ["config", "manifest"])
def test_resume_rejects_config_or_manifest_mismatch(tmp_path, monkeypatch, mismatch):
    _enable_fake_muon(monkeypatch)
    manifest, config = _prepared(tmp_path)
    checkpoint = tmp_path / "training.pt"
    model_factory, _ = _factory()
    _train_args(manifest, config, checkpoint, model_factory=model_factory)
    saved_before = checkpoint.read_bytes()

    if mismatch == "config":
        changed_config = dict(CONFIG, loops=2)
        config.write_text(json.dumps(changed_config), encoding="utf-8")
        resume_manifest = manifest
        resume_config = config
    else:
        other_root = tmp_path / "other"
        other_root.mkdir()
        train, validation = other_root / "train.jsonl", other_root / "validation.jsonl"
        _write_jsonl(train, ["abcxyz", "gh"])
        _write_jsonl(validation, ["i"])
        second = other_root / "prepared"
        prepare_jsonl(
            second,
            train_input=train,
            validation_input=validation,
            tokenizer=FakeTokenizer(),
            tokenizer_name="tests/fake",
            tokenizer_revision="test-v1",
        )
        resume_manifest, resume_config = second / "manifest.json", config

    resumed_factory, _ = _factory()
    with pytest.raises(ValueError, match="metadata does not match"):
        _train_args(
            resume_manifest,
            resume_config,
            checkpoint,
            model_factory=resumed_factory,
            resume=True,
        )
    assert checkpoint.read_bytes() == saved_before


def test_existing_checkpoint_is_never_overwritten_without_resume(tmp_path):
    manifest, config = _prepared(tmp_path)
    checkpoint = tmp_path / "protected.pt"
    checkpoint.write_bytes(b"keep this checkpoint")

    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        train_prepared(config, manifest, checkpoint, device="cpu")
    assert checkpoint.read_bytes() == b"keep this checkpoint"


def test_missing_muon_fails_without_fallback(tmp_path, monkeypatch):
    manifest, config = _prepared(tmp_path)
    monkeypatch.delattr(torch.optim, "Muon", raising=False)

    def model_factory(_config):
        raise AssertionError("model must not be allocated when Muon is missing")

    with pytest.raises(RuntimeError, match="No AdamW fallback"):
        train_prepared(
            config,
            manifest,
            tmp_path / "training.pt",
            total_steps=4,
            warmup_steps=1,
            decay_steps=1,
            device="cpu",
            model_factory=model_factory,
        )


def test_production_guard_rejects_missing_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(RuntimeError, match="no CPU fallback"):
        require_native_cuda_bf16()


def test_run_cap_resumes_same_schedule_horizon_and_weights(tmp_path, monkeypatch):
    _enable_fake_muon(monkeypatch)
    manifest, config = _prepared(tmp_path)
    windows = list(TokenizedDataset(manifest.parent, "train").iter_windows(CONFIG["context_length"]))

    full_factory, full_models = _factory()
    full_checkpoint = tmp_path / "full.pt"
    full_result = _train_args(
        manifest, config, full_checkpoint, model_factory=full_factory,
    )

    capped_factory, capped_models = _factory()
    split_checkpoint = tmp_path / "split.pt"
    first_run = _train_args(
        manifest, config, split_checkpoint,
        model_factory=capped_factory,
        max_run_steps=2,
    )
    assert first_run["stop_reason"] == "run_cap"
    assert first_run["step"] == 2
    assert first_run["trained_tokens"] == sum(
        len(window["target_ids"]) for window, _ in windows[:2]
    )
    checkpoint_after_cap = torch.load(split_checkpoint, map_location="cpu", weights_only=True)
    assert checkpoint_after_cap["cursor"]["step"] == 2

    resumed_factory, resumed_models = _factory()
    second_run = _train_args(
        manifest, config, split_checkpoint,
        model_factory=resumed_factory,
        max_run_steps=2,
        resume=True,
    )

    assert second_run["stop_reason"] == "dataset_exhausted"
    assert second_run["step"] == full_result["step"] == len(windows)
    assert second_run["trained_tokens"] == full_result["trained_tokens"]
    assert [item for model in full_models for item in model.seen] == [
        window["input_ids"] for window, _ in windows
    ]
    assert [item for model in capped_models + resumed_models for item in model.seen] == [
        window["input_ids"] for window, _ in windows
    ]
    for name, tensor in full_models[0].state_dict().items():
        assert torch.equal(tensor, resumed_models[0].state_dict()[name])
    full_state = torch.load(full_checkpoint, map_location="cpu", weights_only=True)
    resumed_state = torch.load(split_checkpoint, map_location="cpu", weights_only=True)
    assert full_state["scheduler"] == resumed_state["scheduler"]


def test_nonfinite_gradients_preserve_last_checkpoint(tmp_path, monkeypatch):
    _enable_fake_muon(monkeypatch)
    manifest, config = _prepared(tmp_path)
    checkpoint = tmp_path / "protected-resume.pt"
    first_factory, _ = _factory()
    _train_args(
        manifest, config, checkpoint,
        model_factory=first_factory,
        max_run_steps=1,
    )
    before = checkpoint.read_bytes()

    def bad_gradient_factory(config):
        return NonFiniteGradientLM(config["vocab_size"], config["width"])

    with pytest.raises(RuntimeError, match="non-finite"):
        _train_args(
            manifest, config, checkpoint,
            model_factory=bad_gradient_factory,
            max_run_steps=1,
            resume=True,
        )
    assert checkpoint.read_bytes() == before
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert saved["cursor"]["step"] == 1


@pytest.mark.parametrize("change", ["triton", "cuda", "precision", "seed"])
def test_resume_rejects_changed_backend_provenance(tmp_path, monkeypatch, change):
    _enable_fake_muon(monkeypatch)
    manifest, config = _prepared(tmp_path)
    checkpoint = tmp_path / "backend.pt"
    first_factory, _ = _factory()
    _train_args(manifest, config, checkpoint, model_factory=first_factory)

    if change == "triton":
        monkeypatch.setattr(trainer.importlib.metadata, "version", lambda package: "different-triton")
    elif change == "cuda":
        monkeypatch.setattr(torch.version, "cuda", "different-cuda-build")
    elif change == "precision":
        monkeypatch.setenv("TRITON_F32_DEFAULT", "tf32")
    else:
        resumed_factory, _ = _factory()
        with pytest.raises(ValueError, match="metadata does not match"):
            _train_args(
                manifest, config, checkpoint,
                model_factory=resumed_factory,
                resume=True,
                seed=8,
            )
        return

    resumed_factory, _ = _factory()
    with pytest.raises(ValueError, match="metadata does not match"):
        _train_args(
            manifest, config, checkpoint,
            model_factory=resumed_factory,
            resume=True,
        )


def test_triton_precision_environment_is_required(monkeypatch):
    monkeypatch.delenv("TRITON_F32_DEFAULT")
    with pytest.raises(RuntimeError, match="must be explicitly configured"):
        trainer._runtime_revisions()


def _has_real_fla_cuda():
    try:
        import importlib.metadata

        return (
            torch.cuda.is_available()
            and torch.cuda.is_bf16_supported(including_emulation=False)
            and importlib.metadata.version("flash-linear-attention") == FLA_VERSION
            and bool(importlib.metadata.version("triton"))
            and bool(os.environ.get("TRITON_F32_DEFAULT"))
        )
    except (importlib.metadata.PackageNotFoundError, RuntimeError, TypeError):
        return False


@pytest.mark.skipif(not _has_real_fla_cuda(), reason="requires native-BF16 CUDA, pinned FLA, Triton, and explicit TRITON_F32_DEFAULT")
def test_real_fla_prepared_data_resume_with_sgd_muon_standin(tmp_path, monkeypatch):
    """Local FLA integration; torch.optim.Muon is deliberately replaced by SGD."""
    muon_calls = _enable_fake_muon(monkeypatch)
    monkeypatch.setattr(trainer.importlib.metadata, "version", _REAL_PACKAGE_VERSION)
    config_data = dict(CONFIG, vocab_size=16, width=16, n_heads=2, memory_dim=4)
    manifest, config = _prepared(tmp_path, config=config_data)
    windows = list(TokenizedDataset(manifest.parent, "train").iter_windows(config_data["context_length"]))
    full_checkpoint, split_checkpoint = tmp_path / "fla-full.pt", tmp_path / "fla-split.pt"

    torch.manual_seed(71)
    full_result = train_prepared(
        config, manifest, full_checkpoint,
        total_steps=2, warmup_steps=0, decay_steps=1,
        checkpoint_every=1, seed=71, device="cuda",
    )
    torch.manual_seed(71)
    first = train_prepared(
        config, manifest, split_checkpoint,
        total_steps=2, warmup_steps=0, decay_steps=1,
        checkpoint_every=1, seed=71, max_run_steps=1, device="cuda",
    )
    second = train_prepared(
        config, manifest, split_checkpoint,
        total_steps=2, warmup_steps=0, decay_steps=1,
        checkpoint_every=1, seed=71, max_run_steps=1, resume=True, device="cuda",
    )

    full_state = torch.load(full_checkpoint, map_location="cpu", weights_only=True)
    split_state = torch.load(split_checkpoint, map_location="cpu", weights_only=True)
    assert first["stop_reason"] == "run_cap"
    assert second["step"] == full_result["step"] == min(2, len(windows))
    assert second["trained_tokens"] == full_result["trained_tokens"]
    for name, tensor in full_state["model"].items():
        torch.testing.assert_close(tensor, split_state["model"][name], rtol=1e-4, atol=1e-5)
    assert muon_calls


# Token-ratio mixing of a primary and a secondary prepared manifest (rondo.mix).
MIX_PRIMARY_TEXTS = ["abcdefgh"[: 3 + index % 6] for index in range(80)]
MIX_SECONDARY_TEXTS = ["abcdefgh", "hgfedcba"]


def _prepared_at(root, train_texts, tokenizer_revision="test-v1"):
    root.mkdir(parents=True, exist_ok=True)
    train, validation = root / "train.jsonl", root / "validation.jsonl"
    _write_jsonl(train, train_texts)
    _write_jsonl(validation, ["i"])
    output = root / "prepared"
    prepare_jsonl(
        output,
        train_input=train,
        validation_input=validation,
        tokenizer=FakeTokenizer(),
        tokenizer_name="tests/fake",
        tokenizer_revision=tokenizer_revision,
    )
    return output / "manifest.json"


def _mix_inputs(tmp_path, config=CONFIG):
    primary = _prepared_at(tmp_path / "primary", MIX_PRIMARY_TEXTS)
    secondary = _prepared_at(tmp_path / "secondary", MIX_SECONDARY_TEXTS)
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    return primary, secondary, config_path


def _mix_args(primary, config, checkpoint, *, secondary=None, model_factory=None, **kwargs):
    return train_prepared(
        config,
        primary,
        checkpoint,
        total_steps=kwargs.pop("total_steps", 400),
        warmup_steps=1,
        decay_steps=1,
        checkpoint_every=kwargs.pop("checkpoint_every", 1),
        device="cpu",
        seed=kwargs.pop("seed", 17),
        model_factory=model_factory,
        secondary_manifest_path=secondary,
        **kwargs,
    )


def _mix_windows(manifest):
    return {tuple(window["input_ids"]) for window, _ in TokenizedDataset(manifest.parent, "train").iter_windows(
        CONFIG["context_length"])}


def test_mixed_stream_hits_95_5_within_mixer_bound(tmp_path, monkeypatch):
    _enable_fake_muon(monkeypatch)
    primary, secondary, config = _mix_inputs(tmp_path)
    model_factory, models = _factory()

    result = _mix_args(primary, config, tmp_path / "mix.pt", secondary=secondary,
                       model_factory=model_factory, checkpoint_every=50)

    mix = result["mix"]
    total = mix["tokens"][PRIMARY] + mix["tokens"][SECONDARY]
    assert mix["weights"] == {PRIMARY: 19, SECONDARY: 1}  # 0.05 reduced to the integer ratio 19:1
    assert mix["target_percent"] == {PRIMARY: 95.0, SECONDARY: 5.0}
    assert result["stop_reason"] == "source_exhausted"
    assert mix["exhausted_sources"] == [SECONDARY]
    assert mix["within_bound"]
    assert mix["deviation_tokens"] <= mix["error_bound_tokens"]
    assert result["trained_tokens"] == total
    assert len(models[0].seen) == sum(mix["selected"].values()) == result["step"]
    assert abs(mix["actual_percent"][SECONDARY] - 5.0) <= 100 * mix["error_bound_tokens"] / total
    allowed = _mix_windows(primary) | _mix_windows(secondary)
    assert {tuple(ids) for ids in models[0].seen} <= allowed


def test_mixed_capped_resume_matches_uninterrupted(tmp_path, monkeypatch):
    _enable_fake_muon(monkeypatch)
    primary, secondary, config = _mix_inputs(tmp_path)
    full_factory, full_models = _factory()
    full = _mix_args(primary, config, tmp_path / "full.pt", secondary=secondary, model_factory=full_factory)

    split_factory, split_models = _factory()
    split = tmp_path / "split.pt"
    resume = False
    while True:
        result = _mix_args(primary, config, split, secondary=secondary, model_factory=split_factory,
                           max_run_steps=5, resume=resume)
        resume = True
        if result["stop_reason"] != "run_cap":
            break

    assert result["stop_reason"] == full["stop_reason"] == "source_exhausted"
    assert result["step"] == full["step"]
    assert result["trained_tokens"] == full["trained_tokens"]
    assert result["mix"] == full["mix"]
    assert [item for model in split_models for item in model.seen] == [
        item for model in full_models for item in model.seen
    ]
    for name, tensor in full_models[0].state_dict().items():
        assert torch.equal(tensor, split_models[-1].state_dict()[name])


def test_mixed_interrupted_resume_replays_mix_exactly(tmp_path, monkeypatch):
    _enable_fake_muon(monkeypatch)
    primary, secondary, config = _mix_inputs(tmp_path)
    full_factory, full_models = _factory()
    full = _mix_args(primary, config, tmp_path / "full.pt", secondary=secondary, model_factory=full_factory)

    interrupted_factory, interrupted_models = _factory(interrupt_first=[4])
    checkpoint = tmp_path / "interrupted.pt"
    with pytest.raises(KeyboardInterrupt):
        _mix_args(primary, config, checkpoint, secondary=secondary, model_factory=interrupted_factory)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert saved["cursor"]["step"] == 3
    assert set(saved["cursor"]) == {"step", "mix_state", "trained_tokens"}
    assert saved["metadata"]["architecture_config"]["mixture"]["weights"] == {PRIMARY: 19, SECONDARY: 1}

    resumed_factory, resumed_models = _factory()
    resumed = _mix_args(primary, config, checkpoint, secondary=secondary,
                        model_factory=resumed_factory, resume=True)

    assert [item for model in interrupted_models + resumed_models for item in model.seen] == [
        item for model in full_models for item in model.seen
    ]
    assert resumed["mix"] == full["mix"]
    assert resumed["trained_tokens"] == full["trained_tokens"]
    for name, tensor in full_models[0].state_dict().items():
        assert torch.equal(tensor, resumed_models[0].state_dict()[name])


@pytest.mark.parametrize("change", ["fraction", "single_source"])
def test_mixed_resume_rejects_changed_mixture(tmp_path, monkeypatch, change):
    _enable_fake_muon(monkeypatch)
    primary, secondary, config = _mix_inputs(tmp_path)
    checkpoint = tmp_path / "mixture.pt"
    first_factory, _ = _factory()
    _mix_args(primary, config, checkpoint, secondary=secondary, model_factory=first_factory, max_run_steps=2)
    saved_before = checkpoint.read_bytes()

    resumed_factory, _ = _factory()
    with pytest.raises(ValueError, match="metadata does not match"):
        if change == "fraction":
            _mix_args(primary, config, checkpoint, secondary=secondary, model_factory=resumed_factory,
                      secondary_fraction=0.1, resume=True)
        else:
            _mix_args(primary, config, checkpoint, model_factory=resumed_factory, resume=True)
    assert checkpoint.read_bytes() == saved_before


@pytest.mark.parametrize("fraction", [0, 1, 0.0, 1.0, -0.05, 1.5, float("nan"), float("inf"), "0.05", True, 1e-7])
def test_invalid_secondary_fraction_is_rejected(tmp_path, monkeypatch, fraction):
    _enable_fake_muon(monkeypatch)
    primary, secondary, config = _mix_inputs(tmp_path)

    with pytest.raises(ValueError, match="secondary fraction"):
        _mix_args(primary, config, tmp_path / "bad.pt", secondary=secondary, secondary_fraction=fraction)
    assert not (tmp_path / "bad.pt").exists()


def test_secondary_fraction_requires_secondary_manifest(tmp_path, monkeypatch):
    _enable_fake_muon(monkeypatch)
    primary, _, config = _mix_inputs(tmp_path)

    with pytest.raises(ValueError, match="requires a secondary manifest"):
        _mix_args(primary, config, tmp_path / "bad.pt", secondary_fraction=0.05)


def test_mix_rejects_identical_or_mismatched_tokenizer_manifests(tmp_path, monkeypatch):
    _enable_fake_muon(monkeypatch)
    primary, secondary, config = _mix_inputs(tmp_path)

    with pytest.raises(ValueError, match="must differ"):
        _mix_args(primary, config, tmp_path / "same.pt", secondary=primary)

    other_tokenizer = _prepared_at(tmp_path / "other", MIX_SECONDARY_TEXTS, tokenizer_revision="test-v2")
    with pytest.raises(ValueError, match="tokenizer must match"):
        _mix_args(primary, config, tmp_path / "tok.pt", secondary=other_tokenizer)
    assert not (tmp_path / "tok.pt").exists()
