import pytest
import torch

from rondo.generation import generate
from rondo.gdn import ReferenceGDN
from rondo.memory import HashedNgramMemory
from rondo.model import RondoLM


def test_generation_extends_prefix_and_restores_mode():
    torch.manual_seed(3)
    model = RondoLM(16, 8, 2, gdn_modules=[ReferenceGDN(8, 2) for _ in range(6)],
                    memory=HashedNgramMemory(8, 32, 32), loops=2)
    model.train()
    tokens = torch.tensor([[1, 2, 3]])
    output = generate(model, tokens, 2)
    assert output.shape == (1, 5)
    assert torch.equal(output[:, :3], tokens)
    assert output[0, 3] == model(tokens)[0, -1].argmax()
    assert model.training
    with pytest.raises(ValueError):
        generate(model, tokens[:, :0], 1)
