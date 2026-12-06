import copy
import json

import pytest
import torch

from scripts import sft
from scripts.dpo import dpo_loss


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(16, 8)
        self.head = torch.nn.Linear(8, 16)
        self.calls = []

    def forward(self, ids):
        self.calls.append(tuple(ids.shape))
        return self.head(self.embedding(ids))


EXAMPLES = [([1, 2, 3], [-100, 2, 3]),
            ([1, 4, 5, 6, 7], [-100, -100, 5, 6, 7]),
            ([1, 8], [-100, 8]),
            ([1, 9, 10, 11], [-100, 9, 10, 11])]


def test_sft_batch_gradient_matches_accumulation_and_padding():
    torch.manual_seed(1)
    batched = TinyModel()
    single = copy.deepcopy(batched)
    total_tokens = sum(sum(label != -100 for label in labels[1:]) for _, labels in EXAMPLES)
    for start in range(0, len(EXAMPLES), 2):
        scores, counts = sft.batch_response_logp(batched, EXAMPLES[start:start + 2], 'cpu')
        assert sum(counts) > 0
        (-scores.sum() / total_tokens).backward()
    for example in EXAMPLES:
        score, count = sft.response_logp(single, example, 'cpu')
        assert count > 0
        (-score / total_tokens).backward()
    for a, b in zip(batched.parameters(), single.parameters()):
        torch.testing.assert_close(a.grad, b.grad, rtol=1e-5, atol=1e-6)
    scores, _ = sft.batch_response_logp(batched, EXAMPLES[:2], 'cpu')
    alone, _ = sft.response_logp(batched, EXAMPLES[0], 'cpu')
    torch.testing.assert_close(scores[0], alone)
    assert batched.calls[0] == (2, 4)


def test_dpo_batch_gradient_matches_single_pairs():
    torch.manual_seed(2)
    batched = TinyModel()
    single = copy.deepcopy(batched)
    reference = copy.deepcopy(batched).requires_grad_(False)
    pairs = [(EXAMPLES[0], EXAMPLES[1]), (EXAMPLES[2], EXAMPLES[3])]
    examples = [p[0] for p in pairs] + [p[1] for p in pairs]
    policy, _ = sft.batch_response_logp(batched, examples, 'cpu')
    with torch.no_grad():
        ref, _ = sft.batch_response_logp(reference, examples, 'cpu')
    loss, _, _ = dpo_loss(policy[:2], policy[2:], ref[:2], ref[2:])
    loss.mean().backward()
    for chosen, rejected in pairs:
        pc, _ = sft.response_logp(single, chosen, 'cpu')
        pr, _ = sft.response_logp(single, rejected, 'cpu')
        with torch.no_grad():
            rc, _ = sft.response_logp(reference, chosen, 'cpu')
            rr, _ = sft.response_logp(reference, rejected, 'cpu')
        (dpo_loss(pc, pr, rc, rr)[0] / len(pairs)).backward()
    for a, b in zip(batched.parameters(), single.parameters()):
        torch.testing.assert_close(a.grad, b.grad, rtol=1e-5, atol=1e-6)
    assert batched.calls == [(4, 4)]


@pytest.mark.parametrize('mode', ['sft', 'dpo'])
@pytest.mark.parametrize('value', ['0', '-1'])
def test_invalid_micro_batch(mode, value, tmp_path):
    args = sft.parser_for(mode).parse_args(['--config', str(tmp_path / 'config'),
        '--data', str(tmp_path / 'data'), '--output', str(tmp_path / 'out'),
        '--pretrained' if mode == 'sft' else '--sft', str(tmp_path / 'base'),
        '--micro-batch', value])
    with pytest.raises(ValueError):
        sft.train(args, mode=mode)


def test_train_batches_and_logs(tmp_path, monkeypatch):
    config = tmp_path / 'config.json'
    config.write_text(json.dumps({'context_length': 128}), encoding='utf-8')
    data = tmp_path / 'data.jsonl'
    data.write_text(''.join(json.dumps({'messages': [{'role': 'assistant', 'content': text}]}) + '\n'
                            for text in ('a', 'abc', 'abcd', 'abcdef')), encoding='utf-8')
    checkpoint = tmp_path / 'base.pt'
    checkpoint.write_bytes(b'base')
    class Tokenizer:
        def encode(self, text, *, add_special_tokens):
            return [3 + ord(c) % 10 for c in text]
    model = TinyModel()
    monkeypatch.setattr(sft, 'load_model_for_inference', lambda *args: model)
    monkeypatch.setattr(sft, 'load_local_tokenizer', Tokenizer)
    monkeypatch.setattr(sft, 'build_optimizer', lambda model, **kw: torch.optim.AdamW(model.parameters(), lr=0.01))
    log = tmp_path / 'log.jsonl'
    args = sft.parser_for('sft').parse_args(['--config', str(config), '--data', str(data),
        '--pretrained', str(checkpoint), '--output', str(tmp_path / 'sft.pt'), '--device', 'cpu',
        '--val-fraction', '0', '--micro-batch', '2', '--accum-steps', '2', '--log-file', str(log)])
    assert sft.train(args)['steps'] == 1
    record = json.loads(log.read_text(encoding='utf-8'))
    assert record['micro_batch'] == 2 and record['samples_per_step'] == 4
    assert [shape[0] for shape in model.calls] == [2, 2]


def test_dpo_train_uses_one_forward_per_model(tmp_path, monkeypatch):
    config = tmp_path / 'config.json'
    config.write_text(json.dumps({'context_length': 128}), encoding='utf-8')
    data = tmp_path / 'data.jsonl'
    data.write_text(''.join(json.dumps({'prompt': [{'role': 'user', 'content': text}],
                                       'chosen': 'yes', 'rejected': 'no'}) + '\n'
                            for text in ('a', 'longer')), encoding='utf-8')
    checkpoint = tmp_path / 'sft.pt'
    torch.save({'format': 'rondo-sft-1'}, checkpoint)
    class Tokenizer:
        def encode(self, text, *, add_special_tokens):
            return [3 + ord(c) % 10 for c in text]
    calls = []
    class RecordingModel(TinyModel):
        def forward(self, ids):
            calls.append((ids.shape[0], torch.is_grad_enabled()))
            return super().forward(ids)
    monkeypatch.setattr(sft, 'load_model_for_inference', lambda *args: RecordingModel())
    monkeypatch.setattr(sft, 'load_local_tokenizer', Tokenizer)
    log = tmp_path / 'log.jsonl'
    args = sft.parser_for('dpo').parse_args(['--config', str(config), '--data', str(data),
        '--sft', str(checkpoint), '--output', str(tmp_path / 'dpo.pt'), '--device', 'cpu',
        '--val-fraction', '0', '--micro-batch', '2', '--log-file', str(log)])
    assert sft.train(args, mode='dpo')['steps'] == 1
    assert calls == [(4, True), (4, False)]
    record = json.loads(log.read_text(encoding='utf-8'))
    assert record['samples_per_step'] == 2
    assert 'reward_margin' in record and 'reward_accuracy' in record
