import math

import torch

from scripts.dpo import dpo_loss, encode_pair


class Tokenizer:
    def encode(self, text, *, add_special_tokens):
        return [3 + ord(c) % 20 for c in text]


def test_dpo_equal_and_update():
    chosen = torch.tensor(0.0, requires_grad=True)
    rejected = torch.tensor(0.0, requires_grad=True)
    optimizer = torch.optim.SGD([chosen, rejected], lr=1)
    loss, _, _ = dpo_loss(chosen, rejected, torch.tensor(0.), torch.tensor(0.))
    assert abs(loss.item() - math.log(2)) < 1e-6
    loss.backward()
    optimizer.step()
    updated, margin, accuracy = dpo_loss(chosen, rejected, torch.tensor(0.), torch.tensor(0.))
    assert updated < loss and margin > 0 and accuracy == 1


def test_pair_masks_prior_assistant_and_drops_truncated_answer():
    row = {'prompt': [{'role': 'assistant', 'content': 'previous'}, {'role': 'user', 'content': 'hi'}],
           'chosen': 'yes', 'rejected': 'no'}
    pair = encode_pair(Tokenizer(), row, 200)
    assert sum(x != -100 for x in pair[0][1]) == 4
    assert encode_pair(Tokenizer(), row, 5) is None
