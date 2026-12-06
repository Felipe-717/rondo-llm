import json
import os

import pytest
import torch
from torch import nn

import scripts.train_prepared as trainer
from rondo.data import TokenizedDataset, prepare_jsonl
from scripts.train_prepared import MAX_CONSECUTIVE_SKIPPED_STEPS, main, train_prepared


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
    def __init__(self, vocab_size, width):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, width)
        self.hidden = nn.Linear(width, width, bias=False)
        self.lm_head = nn.Linear(width, vocab_size, bias=False)
        self.seen = []

    def forward(self, input_ids):
        self.seen.append(input_ids.detach().cpu().tolist()[0])
        return self.lm_head(torch.tanh(self.hidden(self.embedding(input_ids))))


class _InfiniteGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits):
        return logits

    @staticmethod
    def backward(ctx, gradient):
        return torch.full_like(gradient, float("inf"))


class FlakyLM(TinyLM):
    """Produces non-finite gradients on its first ``bad_forwards`` forward passes."""

    def __init__(self, vocab_size, width, bad_forwards=0):
        super().__init__(vocab_size, width)
        self.bad_forwards = bad_forwards

    def forward(self, input_ids):
        logits = super().forward(input_ids)
        if self.bad_forwards > 0:
            self.bad_forwards -= 1
            return _InfiniteGradient.apply(logits)
        return logits


class FakeScaler:
    """Test double for torch.amp.GradScaler: records call order and halves the scale on every update."""

    def __init__(self, events, scale=65536.0):
        self.events = events
        self.scale_value = scale
        self.loaded = None

    def scale(self, loss):
        self.events.append("scale")
        return loss

    def unscale_(self, optimizer):
        self.events.append("unscale")

    def step(self, optimizer):
        self.events.append("step")
        optimizer.step()

    def update(self):
        self.events.append("update")
        self.scale_value *= 0.5

    def state_dict(self):
        return {"scale": self.scale_value}

    def load_state_dict(self, state):
        self.loaded = state
        self.scale_value = state["scale"]


@pytest.fixture(autouse=True)
def _mock_backend_metadata(monkeypatch):
    monkeypatch.setenv("TRITON_F32_DEFAULT", "ieee")
    monkeypatch.setattr(trainer.importlib.metadata, "version", lambda package: "test-triton-3.2")


@pytest.fixture
def fake_muon(monkeypatch):
    def build(parameters, *, lr, weight_decay):
        return torch.optim.SGD(parameters, lr=lr, weight_decay=weight_decay, momentum=0.9)

    monkeypatch.setattr(torch.optim, "Muon", build, raising=False)


def _prepared(tmp_path, train_texts=("abcdef", "gh")):
    train, validation = tmp_path / "train.jsonl", tmp_path / "validation.jsonl"
    train.write_text("".join(json.dumps({"text": t}) + "\n" for t in train_texts), encoding="utf-8")
    validation.write_text(json.dumps({"text": "i"}) + "\n", encoding="utf-8")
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
    config_path.write_text(json.dumps(CONFIG), encoding="utf-8")
    return output / "manifest.json", config_path


def _windows(manifest):
    return [window for window, _ in TokenizedDataset(manifest.parent, "train").iter_windows(CONFIG["context_length"])]


def _run(manifest, config, checkpoint, *, model_factory, precision="bf16", scaler=None, **kwargs):
    if precision == "fp16":
        kwargs.setdefault("scaler_factory", lambda: scaler)
    return train_prepared(
        config,
        manifest,
        checkpoint,
        total_steps=kwargs.pop("total_steps", 4),
        warmup_steps=1,
        decay_steps=1,
        checkpoint_every=kwargs.pop("checkpoint_every", 1),
        device="cpu",
        seed=17,
        model_factory=model_factory,
        precision=precision,
        **kwargs,
    )


def _factory(make):
    models = []

    def create(config):
        model = make(config)
        models.append(model)
        return model

    return create, models


def _plain(config):
    return TinyLM(config["vocab_size"], config["width"])


# CLI: --precision flag, defaults, and CUDA requirements per precision.

def _cli_args(tmp_path, *extra):
    return ["--config", str(tmp_path / "config.json"), "--manifest", str(tmp_path / "manifest.json"),
            "--checkpoint", str(tmp_path / "cli.pt"), *extra]


def _stub_train(monkeypatch, recorded):
    def fake(config, manifest, checkpoint, **kwargs):
        recorded.update(kwargs)
        return {"stop_reason": "planned_steps", "step": 1, "steps_this_run": 1, "trained_tokens": 1,
                "last_loss": 0.5, "skipped_steps": 2}

    monkeypatch.setattr(trainer, "train_prepared", fake)


def test_cli_precision_defaults_to_bf16(monkeypatch, tmp_path):
    recorded = {}
    _stub_train(monkeypatch, recorded)
    monkeypatch.setattr(trainer, "require_native_cuda_bf16", lambda: None)

    main(_cli_args(tmp_path))

    assert recorded["precision"] == "bf16"


def test_cli_fp16_needs_cuda_but_not_native_bf16(monkeypatch, tmp_path, capsys):
    recorded = {}
    _stub_train(monkeypatch, recorded)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=False: False)

    def forbidden():
        raise AssertionError("fp16 must not require native BF16")

    monkeypatch.setattr(trainer, "require_native_cuda_bf16", forbidden)

    main(_cli_args(tmp_path, "--precision", "fp16"))

    assert recorded["precision"] == "fp16"
    assert "precision=fp16 skipped_steps=2" in capsys.readouterr().out


def test_cli_fp16_without_cuda_fails_before_training(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def forbidden(*args, **kwargs):
        raise AssertionError("training must not start without CUDA")

    monkeypatch.setattr(trainer, "train_prepared", forbidden)

    with pytest.raises(SystemExit):
        main(_cli_args(tmp_path, "--precision", "fp16"))
    assert "no CPU fallback" in capsys.readouterr().err


def test_cli_rejects_unknown_precision(tmp_path, capsys):
    with pytest.raises(SystemExit):
        main(_cli_args(tmp_path, "--precision", "fp8"))
    assert "invalid choice" in capsys.readouterr().err


def test_train_prepared_rejects_bad_precision_and_stray_scaler(tmp_path):
    manifest, config = _prepared(tmp_path)

    with pytest.raises(ValueError, match="precision must be one of"):
        train_prepared(config, manifest, tmp_path / "a.pt", precision="fp8", device="cpu")
    with pytest.raises(ValueError, match="scaler_factory requires precision fp16"):
        train_prepared(config, manifest, tmp_path / "b.pt", precision="bf16",
                       scaler_factory=lambda: None, device="cpu")
    assert not (tmp_path / "a.pt").exists() and not (tmp_path / "b.pt").exists()


# Metadata and resume: precision is recorded, bf16 metadata is unchanged, mismatches are refused.

def test_bf16_metadata_has_no_precision_field_and_fp16_records_it(tmp_path, fake_muon):
    manifest, config = _prepared(tmp_path)
    bf16_checkpoint = tmp_path / "bf16.pt"
    _run(manifest, config, bf16_checkpoint, model_factory=_factory(_plain)[0], total_steps=2)
    bf16_saved = torch.load(bf16_checkpoint, map_location="cpu", weights_only=True)

    events = []
    fp16_checkpoint = tmp_path / "fp16.pt"
    _run(manifest, config, fp16_checkpoint, model_factory=_factory(_plain)[0], precision="fp16",
         scaler=FakeScaler(events), total_steps=2)
    fp16_saved = torch.load(fp16_checkpoint, map_location="cpu", weights_only=True)

    assert bf16_saved["metadata"]["dtype"] == "float32"
    assert "precision" not in bf16_saved["metadata"]["architecture_config"]["training"]
    assert fp16_saved["metadata"]["dtype"] == "float16"
    assert fp16_saved["metadata"]["architecture_config"]["training"]["precision"] == "fp16"
    assert set(fp16_saved["scheduler"]) == {"scheduler", "scaler", "skipped_steps"}


@pytest.mark.parametrize("saved_as, resumed_as", [("bf16", "fp16"), ("fp16", "bf16")])
def test_resume_with_other_precision_is_refused(tmp_path, fake_muon, saved_as, resumed_as):
    manifest, config = _prepared(tmp_path)
    checkpoint = tmp_path / "precision.pt"
    _run(manifest, config, checkpoint, model_factory=_factory(_plain)[0], precision=saved_as,
         scaler=FakeScaler([]), total_steps=3, max_run_steps=1)
    before = checkpoint.read_bytes()

    with pytest.raises(ValueError, match="metadata does not match"):
        _run(manifest, config, checkpoint, model_factory=_factory(_plain)[0], precision=resumed_as,
             scaler=FakeScaler([]), total_steps=3, resume=True)
    assert checkpoint.read_bytes() == before


# Step ordering: unscale before clipping, then step and update.

def test_fp16_unscales_before_clip_and_steps_in_order(tmp_path, monkeypatch, fake_muon):
    manifest, config = _prepared(tmp_path)
    events = []
    original_clip = torch.nn.utils.clip_grad_norm_

    def recording_clip(*args, **kwargs):
        events.append("clip")
        return original_clip(*args, **kwargs)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", recording_clip)
    _run(manifest, config, tmp_path / "order.pt", model_factory=_factory(_plain)[0], precision="fp16",
         scaler=FakeScaler(events), total_steps=3, max_run_steps=1)

    assert events == ["scale", "unscale", "clip", "step", "update"]


# Skipped steps: no scheduler, token, or step progress; the same window is retried.

def test_nonfinite_fp16_steps_are_skipped_and_retried_without_changing_weights(tmp_path, fake_muon):
    manifest, config = _prepared(tmp_path)
    windows = _windows(manifest)

    clean_factory, clean_models = _factory(_plain)
    clean = _run(manifest, config, tmp_path / "clean.pt", model_factory=clean_factory, precision="fp16",
                 scaler=FakeScaler([]))

    flaky_factory, flaky_models = _factory(lambda c: FlakyLM(c["vocab_size"], c["width"], bad_forwards=2))
    events = []
    flaky = _run(manifest, config, tmp_path / "flaky.pt", model_factory=flaky_factory, precision="fp16",
                 scaler=FakeScaler(events))

    assert flaky["skipped_steps"] == 2
    assert flaky["step"] == clean["step"] == len(windows)
    assert flaky["trained_tokens"] == clean["trained_tokens"]
    assert flaky["stop_reason"] == clean["stop_reason"]
    assert events.count("update") == len(windows) + 2
    seen = flaky_models[0].seen
    assert seen[:3] == [windows[0]["input_ids"]] * 3
    assert seen[3:] == [window["input_ids"] for window in windows[1:]]
    for name, tensor in clean_models[0].state_dict().items():
        assert torch.equal(tensor, flaky_models[0].state_dict()[name])
    saved = torch.load(tmp_path / "flaky.pt", map_location="cpu", weights_only=True)
    assert saved["scheduler"]["skipped_steps"] == 2
    assert saved["scheduler"]["scheduler"]["last_epoch"] == len(windows)
    assert saved["cursor"]["trained_tokens"] == flaky["trained_tokens"]


def test_skipped_count_and_scaler_state_survive_resume(tmp_path, fake_muon):
    manifest, config = _prepared(tmp_path)
    assert len(_windows(manifest)) >= 4  # the capped run and the resumed run must both see steps

    full_scaler = FakeScaler([])
    full_factory, _ = _factory(lambda c: FlakyLM(c["vocab_size"], c["width"], bad_forwards=1))
    full = _run(manifest, config, tmp_path / "full.pt", model_factory=full_factory, precision="fp16",
                scaler=full_scaler)

    split_scaler = FakeScaler([])
    split_factory, _ = _factory(lambda c: FlakyLM(c["vocab_size"], c["width"], bad_forwards=1))
    split = tmp_path / "split.pt"
    first = _run(manifest, config, split, model_factory=split_factory, precision="fp16",
                 scaler=split_scaler, max_run_steps=2)
    assert first["stop_reason"] == "run_cap"
    assert first["skipped_steps"] == 1

    resumed_scaler = FakeScaler([])
    resumed_factory, _ = _factory(_plain)
    resumed = _run(manifest, config, split, model_factory=resumed_factory, precision="fp16",
                   scaler=resumed_scaler, resume=True)

    assert resumed_scaler.loaded == {"scale": 65536.0 * 0.5 ** 3}
    assert resumed["skipped_steps"] == full["skipped_steps"] == 1
    assert resumed["step"] == full["step"]
    assert resumed["trained_tokens"] == full["trained_tokens"]
    assert resumed_scaler.scale_value == full_scaler.scale_value


def test_repeated_nonfinite_fp16_steps_stop_with_clear_error(tmp_path, fake_muon):
    manifest, config = _prepared(tmp_path)
    events = []
    factory, _ = _factory(lambda c: FlakyLM(c["vocab_size"], c["width"], bad_forwards=10**6))
    checkpoint = tmp_path / "never.pt"

    with pytest.raises(RuntimeError, match="consecutive steps for non-finite gradients"):
        _run(manifest, config, checkpoint, model_factory=factory, precision="fp16", scaler=FakeScaler(events))
    assert events.count("update") == MAX_CONSECUTIVE_SKIPPED_STEPS + 1
    assert "step" not in events
    assert not checkpoint.exists()


def test_bf16_run_reports_no_skipped_steps_and_builds_no_scaler(tmp_path, fake_muon, monkeypatch):
    manifest, config = _prepared(tmp_path)
    monkeypatch.setattr(torch.amp, "GradScaler", lambda *args, **kwargs: pytest.fail("bf16 built a GradScaler"))

    result = _run(manifest, config, tmp_path / "bf16.pt", model_factory=_factory(_plain)[0], total_steps=2)

    assert result["precision"] == "bf16"
    assert result["skipped_steps"] == 0


# Real GradScaler on CUDA: not exercised on this CPU-only machine.

@pytest.mark.skipif(not torch.cuda.is_available(),
                    reason="requires a CUDA GPU; the real torch.amp.GradScaler path is not run on this CPU-only machine")
def test_real_grad_scaler_fp16_runs_on_cuda(tmp_path, fake_muon):
    manifest, config = _prepared(tmp_path)
    result = train_prepared(
        config, manifest, tmp_path / "cuda.pt", total_steps=2, warmup_steps=0, decay_steps=1,
        checkpoint_every=1, device="cuda", precision="fp16",
        model_factory=lambda c: TinyLM(c["vocab_size"], c["width"]).cuda(),
    )
    assert result["precision"] == "fp16"
    assert result["step"] == 2
    assert os.path.exists(tmp_path / "cuda.pt")
