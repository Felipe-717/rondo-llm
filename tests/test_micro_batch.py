import copy
import json

import pytest
import torch

from rondo.data import TokenizedDataset, prepare_jsonl
from rondo.gdn import ReferenceGDN
from rondo.memory import HashedNgramMemory
from rondo.model import RondoLM
from scripts import train_prepared as trainer


def tiny_model():
    return RondoLM(16, 8, 2, gdn_modules=[ReferenceGDN(8, 2) for _ in range(6)],
                   memory=HashedNgramMemory(8, 17, 19), loops=1)


def windows():
    return [
        {"input_ids": [1, 2, 3], "target_ids": [2, 3, 4]},
        {"input_ids": [5], "target_ids": [6]},
        {"input_ids": [7, 8], "target_ids": [8, 9]},
        {"input_ids": [2, 4, 6], "target_ids": [4, 6, 8]},
    ]


def test_right_padding_preserves_reference_logits():
    torch.manual_seed(3)
    model = tiny_model().eval()
    with torch.no_grad():
        alone = model(torch.tensor([[5]]))
        padded = model(torch.tensor([[5, 0, 0], [1, 2, 3]]))
    torch.testing.assert_close(padded[0, :1], alone[0], rtol=1e-5, atol=1e-6)


def test_padding_and_token_weighted_gradients():
    torch.manual_seed(4)
    batched = tiny_model()
    single = copy.deepcopy(batched)
    group = windows()
    count = sum(len(w["target_ids"]) for w in group)
    observed = []
    handle = batched.register_forward_pre_hook(lambda _, args: observed.append(args[0].clone()))
    total = sum(trainer._batch_loss_sum(batched, group[i:i + 2], "cpu", torch.bfloat16)
                for i in range(0, len(group), 2))
    (total / count).backward()
    handle.remove()
    assert observed[0].tolist() == [[1, 2, 3], [5, 0, 0]]
    expected = sum(trainer.compute_window_loss(single, w, "cpu") * len(w["target_ids"]) for w in group)
    (expected / count).backward()
    torch.testing.assert_close(total.detach(), expected.detach(), rtol=1e-5, atol=1e-6)
    for left, right in zip(batched.parameters(), single.parameters()):
        torch.testing.assert_close(left.grad, right.grad, rtol=2e-4, atol=2e-6)


class Tokenizer:
    def encode(self, text, *, add_special_tokens):
        return [ord(c) - 96 for c in text]


def test_resume_and_batched_evaluation(tmp_path, monkeypatch):
    monkeypatch.setenv("TRITON_F32_DEFAULT", "ieee")
    monkeypatch.setattr(trainer.importlib.metadata, "version", lambda _: "test")
    train, val = tmp_path / "train", tmp_path / "val"
    train.write_text(''.join(json.dumps({"text": s}) + '\n' for s in ["abcde", "fghij", "klmno", "abcde"]), encoding="utf-8")
    val.write_text(''.join(json.dumps({"text": s}) + '\n' for s in ["abcde", "fg"]), encoding="utf-8")
    root = tmp_path / "prepared"
    prepare_jsonl(root, train_input=train, validation_input=val, tokenizer=Tokenizer(),
                  tokenizer_name="test", tokenizer_revision="test")
    config = tmp_path / "config.json"
    config.write_text('{"context_length": 2}', encoding="utf-8")
    models = []
    def factory(_):
        model = tiny_model()
        models.append(model)
        return model
    options = dict(total_steps=2, warmup_steps=0, decay_steps=1, device="cpu",
                   model_factory=factory, optimizer_factory=lambda model, **kw: torch.optim.SGD(model.parameters(), lr=0.01),
                   micro_batch=2, accum_steps=2, log_file=tmp_path / "log", log_every=1, eval_every=1)
    checkpoint = tmp_path / "checkpoint"
    first = trainer.train_prepared(config, root / "manifest.json", checkpoint, max_run_steps=1, **options)
    train_windows = list(TokenizedDataset(root, "train").iter_windows(2))
    assert first["cursor"] == train_windows[3][1]
    assert first["trained_tokens"] == sum(len(w[0]["target_ids"]) for w in train_windows[:4])
    validation = [w for w, _ in TokenizedDataset(root, "validation").iter_windows(2)]
    with torch.no_grad():
        expected = sum(trainer.compute_window_loss(models[0], w, "cpu").item() * len(w["target_ids"]) for w in validation)
    rows = [json.loads(line) for line in (tmp_path / "log").read_text(encoding="utf-8").splitlines()]
    assert rows[1]["val_loss"] == pytest.approx(expected / sum(len(w["target_ids"]) for w in validation), rel=1e-6)
    assert rows[0]["micro_batch"] == 2 and rows[0]["windows_per_step"] == 4
    assert rows[0]["valid_tokens_per_step"] == first["trained_tokens"]
    result = trainer.train_prepared(config, root / "manifest.json", checkpoint, resume=True, **options)
    assert result["cursor"] == train_windows[7][1]
    assert result["trained_tokens"] == sum(len(w[0]["target_ids"]) for w in train_windows[:8])
    incomplete = trainer.train_prepared(config, root / "manifest.json", tmp_path / "partial",
        **{**options, "micro_batch": 3, "accum_steps": 3, "log_file": None, "eval_every": 0})
    assert incomplete["step"] == incomplete["trained_tokens"] == 0
    assert incomplete["cursor"] == TokenizedDataset(root, "train").start_cursor()
    assert incomplete["stop_reason"] == "dataset_exhausted"


@pytest.mark.parametrize("options", [{"micro_batch": 0}, {"micro_batch": True}, {"no_tf32": 1}, {"compile_model": 1}])
def test_invalid_options_raise_value_error(tmp_path, options):
    with pytest.raises(ValueError):
        trainer.train_prepared("config", "manifest", tmp_path / "checkpoint", **options)
