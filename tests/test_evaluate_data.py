import json
import math
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F

from rondo.data import TokenizedDataset, prepare_jsonl
from scripts.evaluate_data import evaluate
from scripts.train_local import build_model, make_synthetic_dataset, save_checkpoint


class Tokenizer:
    def encode(self, text, *, add_special_tokens):
        return [int(value) for value in text.split()]


def prepared(tmp_path, validation):
    train = tmp_path / "train.jsonl"
    valid = tmp_path / "validation.jsonl"
    train.write_text(json.dumps({"text": "0 1"}) + "\n", encoding="utf-8")
    valid.write_text("".join(json.dumps({"text": row}) + "\n" for row in validation), encoding="utf-8")
    root = tmp_path / "prepared"
    prepare_jsonl(root, train_input=train, validation_input=valid, tokenizer=Tokenizer(),
                  tokenizer_name="test", tokenizer_revision="1")
    return root


class RecordingModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.windows = []

    def forward(self, ids):
        assert not self.training and not torch.is_grad_enabled()
        self.windows.append(ids.tolist()[0])
        return F.one_hot(ids, num_classes=16).float()


def test_document_windows_and_token_weighted_loss(tmp_path):
    root = prepared(tmp_path, ["1 2 3 4 5", "6 7", "8"])
    model = RecordingModel()
    result = evaluate(model, TokenizedDataset(root, "validation"), context_length=2, vocab_size=16)
    expected = F.cross_entropy(F.one_hot(torch.tensor([1, 2, 3, 4, 6]), 16).float(),
                               torch.tensor([2, 3, 4, 5, 7])).item()
    assert model.windows == [[1, 2], [3, 4], [6]]
    assert result == pytest.approx({"loss": expected, "tokens": 5, "skipped_documents": 1})


def test_empty_targets_and_out_of_vocabulary_fail(tmp_path):
    root = prepared(tmp_path, ["8"])
    dataset = TokenizedDataset(root, "validation")
    with pytest.raises(ValueError, match="no next-token targets"):
        evaluate(RecordingModel(), dataset, context_length=2, vocab_size=16)
    with pytest.raises(ValueError, match="vocabulary"):
        evaluate(RecordingModel(), dataset, context_length=2, vocab_size=8)
    with pytest.raises(ValueError, match="context_length"):
        evaluate(RecordingModel(), dataset, context_length=0, vocab_size=16)


def test_cli_loads_local_checkpoint_and_validates_shards(tmp_path):
    root = prepared(tmp_path, ["1 2 3", "4 5"])
    model = build_model()
    optimizer = torch.optim.AdamW(model.parameters())
    checkpoint = tmp_path / "local.pt"
    save_checkpoint(checkpoint, model, optimizer, step=0, dataset=make_synthetic_dataset(), device="cpu")
    command = [sys.executable, "-m", "scripts.evaluate_data", str(root), str(checkpoint), "--context-length", "2"]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    fields = dict(field.split("=") for field in result.stdout.split())
    assert math.isfinite(float(fields["validation_loss"]))
    assert fields["tokens"] == "3"
    shard = next((root / "validation").iterdir())
    shard.write_text("corrupt", encoding="utf-8")
    assert subprocess.run(command, capture_output=True).returncode != 0
