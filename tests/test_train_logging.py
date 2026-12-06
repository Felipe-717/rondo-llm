import json

import pytest
import torch
from torch import nn

from rondo.data import TokenizedDataset, prepare_jsonl
from scripts import train_prepared as trainer


class Tokenizer:
    def encode(self, text, *, add_special_tokens):
        return [ord(c) - 96 for c in text]


class Model(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embedding = nn.Embedding(16, 4)
        self.head = nn.Linear(4, 16)

    def forward(self, x):
        return self.head(self.embedding(x))


def test_accumulation_and_resume_append(tmp_path, monkeypatch):
    monkeypatch.setenv("TRITON_F32_DEFAULT", "ieee")
    monkeypatch.setattr(trainer.importlib.metadata, "version", lambda _: "test")
    train = tmp_path / "train.jsonl"
    val = tmp_path / "val.jsonl"
    train.write_text(json.dumps({"text": "abcdefghi"}) + "\n", encoding="utf-8")
    val.write_text(json.dumps({"text": "jkl"}) + "\n", encoding="utf-8")
    root = tmp_path / "prepared"
    prepare_jsonl(root, train_input=train, validation_input=val, tokenizer=Tokenizer(),
                  tokenizer_name="test", tokenizer_revision="test")
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"context_length": 2}), encoding="utf-8")
    checkpoint, log = tmp_path / "model.pt", tmp_path / "train.jsonl.log"
    def optimizer(model, **kwargs):
        return torch.optim.SGD(model.parameters(), lr=0.01)
    options = dict(total_steps=2, warmup_steps=0, decay_steps=1, checkpoint_every=1,
                   device="cpu", model_factory=Model, optimizer_factory=optimizer,
                   accum_steps=2, log_file=log, log_every=1, eval_every=1)
    first = trainer.train_prepared(config, root / "manifest.json", checkpoint,
                                   max_run_steps=1, **options)
    result = trainer.train_prepared(config, root / "manifest.json", checkpoint,
                                    resume=True, **options)
    windows = list(TokenizedDataset(root, "train").iter_windows(2))
    assert first["trained_tokens"] == sum(len(w[0]["target_ids"]) for w in windows[:2])
    assert result["trained_tokens"] == sum(len(w[0]["target_ids"]) for w in windows[:4])
    assert result["cursor"] == windows[3][1]
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert [(r["type"], r["step"]) for r in rows] == [("train", 1), ("val", 1), ("train", 2), ("val", 2)]


def test_incomplete_group_does_not_advance(tmp_path, monkeypatch):
    monkeypatch.setenv("TRITON_F32_DEFAULT", "ieee")
    monkeypatch.setattr(trainer.importlib.metadata, "version", lambda _: "test")
    train, val = tmp_path / "train", tmp_path / "val"
    train.write_text('{"text":"abcd"}\n', encoding="utf-8")
    val.write_text('{"text":"ef"}\n', encoding="utf-8")
    root = tmp_path / "prepared"
    prepare_jsonl(root, train_input=train, validation_input=val, tokenizer=Tokenizer(),
                  tokenizer_name="test", tokenizer_revision="test")
    config = tmp_path / "config"
    config.write_text('{"context_length":2}', encoding="utf-8")
    result = trainer.train_prepared(config, root / "manifest.json", tmp_path / "ckpt",
        total_steps=2, warmup_steps=0, decay_steps=1, device="cpu", model_factory=Model,
        optimizer_factory=lambda model, **kw: torch.optim.SGD(model.parameters(), lr=0.01), accum_steps=3)
    assert result["step"] == result["trained_tokens"] == 0
    assert result["cursor"] == TokenizedDataset(root, "train").start_cursor()
    assert result["stop_reason"] == "dataset_exhausted"
