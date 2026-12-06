import json

import pytest
import torch

from scripts import sft


class Tokenizer:
    def encode(self, text, *, add_special_tokens):
        return [3 + ord(c) % 20 for c in text]


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(32, 8)
        self.head = torch.nn.Linear(8, 32)

    def forward(self, ids):
        return self.head(self.embedding(ids))


def test_sft_step_checkpoint_and_log(tmp_path, monkeypatch):
    config = tmp_path / 'config.json'
    config.write_text(json.dumps({'context_length': 128}), encoding='utf-8')
    data = tmp_path / 'data.jsonl'
    data.write_text(json.dumps({'messages': [{'role': 'user', 'content': 'hi'},
                                              {'role': 'assistant', 'content': 'hello'}]}) + '\n', encoding='utf-8')
    checkpoint = tmp_path / 'base.pt'
    checkpoint.write_bytes(b'base')
    output, log = tmp_path / 'sft.pt', tmp_path / 'log.jsonl'
    monkeypatch.setattr(sft, 'load_model_for_inference', lambda *args: Model())
    monkeypatch.setattr(sft, 'load_local_tokenizer', Tokenizer)
    monkeypatch.setattr(sft, 'build_optimizer', lambda model, **kw: torch.optim.AdamW(model.parameters(), lr=0.01))
    args = sft.parser_for('sft').parse_args(['--config', str(config), '--data', str(data),
        '--pretrained', str(checkpoint), '--output', str(output), '--device', 'cpu',
        '--val-fraction', '0', '--steps', '1', '--log-file', str(log)])
    assert sft.train(args)['steps'] == 1
    payload = torch.load(output, map_location='cpu', weights_only=True)
    assert payload['format'] == 'rondo-sft-1'
    assert payload['metadata']['steps'] == 1
    assert json.loads(log.read_text(encoding='utf-8'))['type'] == 'train'


def test_split_and_bad_json(tmp_path):
    rows = [{'messages': [{'role': 'assistant', 'content': 'a'}]}] * 2
    train, val = sft.split_examples(rows, 0)
    assert train == rows and not val
    path = tmp_path / 'bad.jsonl'
    path.write_text('{oops}\n', encoding='utf-8')
    with pytest.raises(ValueError, match='invalid JSONL'):
        sft.read_examples(path)
