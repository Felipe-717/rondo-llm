"""Optimize preferences against a frozen SFT reference model."""

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rondo.chat import _encode, _validate, encode_conversation
from scripts.sft import parser_for, train


def encode_pair(tokenizer, row, max_len):
    prompt = row.get('prompt')
    _validate(prompt)
    chosen, rejected = row.get('chosen'), row.get('rejected')
    if any(not isinstance(x, str) or not x.strip() for x in (chosen, rejected)):
        raise ValueError('chosen and rejected must be non-empty strings')
    prefix_length = sum(2 + len(_encode(tokenizer, m['role'] + '\n'))
                        + len(_encode(tokenizer, m['content'])) + len(_encode(tokenizer, '\n'))
                        for m in prompt)
    pair = []
    for answer in (chosen, rejected):
        encoded = encode_conversation(tokenizer, prompt + [{'role': 'assistant', 'content': answer}], max_len)
        if encoded is None:
            return None
        ids, labels = encoded
        labels[:prefix_length] = [-100] * min(prefix_length, len(labels))
        if not any(label != -100 for label in labels[1:]):
            return None
        pair.append((ids, labels))
    return tuple(pair)


def dpo_loss(policy_chosen, policy_rejected, ref_chosen, ref_rejected, beta=0.1):
    margin = beta * ((policy_chosen - ref_chosen) - (policy_rejected - ref_rejected))
    return -F.logsigmoid(margin), margin.detach(), (margin.detach() > 0).float()


def main():
    parser = parser_for('dpo')
    args = parser.parse_args()
    try:
        print(json.dumps(train(args, mode='dpo')))
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
