import pytest
import torch
from torch import nn

from scripts.evaluate_fla import evaluate
from scripts.sample import sample_tokens


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.lengths = []

    def forward(self, inputs):
        self.lengths.append(inputs.shape[1])
        logits = torch.zeros(*inputs.shape, 5)
        logits[..., 3] = 5
        return logits


class Dataset:
    def iter_windows(self, context_length):
        yield {"input_ids": [0, 1], "target_ids": [3, 3]}, None
        yield {"input_ids": [2], "target_ids": [3]}, None


def test_evaluate_batches_and_weights_tokens():
    one = evaluate(Model(), Dataset(), 2, "cpu", batch_windows=1)
    two = evaluate(Model(), Dataset(), 2, "cpu", batch_windows=2)
    assert one["tokens"] == two["tokens"] == 3
    assert one["loss"] == pytest.approx(two["loss"])


def test_sampling_trims_context_and_stops():
    model = Model()
    assert sample_tokens(model, [0, 1, 2, 3], 2, 3, 0, 2, set(), "cpu") == [3, 3, 3]
    assert model.lengths == [2, 2, 2]
    assert sample_tokens(model, [1], 2, 3, 0, 2, {3}, "cpu") == []
