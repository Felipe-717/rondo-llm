import pytest
import torch
from torch import nn

from rondo.model import RondoLM
from rondo.optim import parameter_groups


def tiny(mode, balanced=False):
    torch.manual_seed(7)
    return RondoLM(21, 8, 2, gdn_modules=[nn.Linear(8, 8, bias=False) for _ in range(6)],
                   loops=3, ffn_hidden=24, loop_mode=mode, loop_balance=balanced)


def test_closed_message_gate_makes_every_pass_equal_to_one_pass():
    model = tiny("message")
    ids = torch.randint(0, 21, (2, 6))
    torch.testing.assert_close(model(ids), model(ids, loops=1), rtol=0, atol=0)
    model(ids).square().mean().backward()
    # Closed gates discard earlier passes, so only the last gate learns until it opens.
    first, last = model.loop_message
    assert last.grad.abs().sum() > 0 and first.grad.abs().sum() == 0
    with torch.no_grad():
        last.fill_(0.5)
    model.zero_grad()
    model(ids).square().mean().backward()
    assert first.grad.abs().sum() > 0
    assert not torch.equal(model(ids), model(ids, loops=1))


@pytest.mark.parametrize("mode", ["message", "attnres"])
@pytest.mark.parametrize("budget", [1, 2, 3])
def test_modes_are_causal_and_train(mode, budget):
    model = tiny(mode)
    ids = torch.randint(0, 21, (2, 8))
    changed = ids.clone()
    changed[:, 5:] = (changed[:, 5:] + 1) % 21
    output = model(ids, loops=budget)
    torch.testing.assert_close(output[:, :5], model(changed, loops=budget)[:, :5])
    torch.testing.assert_close(output[:, -1:], model(ids, loops=budget, last_only=True))
    output.square().mean().backward()
    extras = model.loop_message[budget - 2:budget - 1] if mode == "message" else [model.output_read.query]
    assert all(torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0 for p in extras)
    adamw = {id(p) for p in parameter_groups(model)["adamw"]}
    assert all(id(p) in adamw for name, p in model.named_parameters() if "read" in name or "message" in name)


def test_attnres_zero_query_is_uniform_average_and_reads_per_pass():
    model = tiny("attnres")
    sources = [torch.randn(1, 2, 8) for _ in range(3)]
    torch.testing.assert_close(model.output_read(sources), sum(sources) / 3)
    assert len(model.core_reads) == 3 and len(model.core_reads[0]) == 8
    ids = torch.randint(0, 21, (1, 4))
    model(ids, loops=1).sum().backward()
    assert model.core_reads[1][0].query.grad is None


def test_invalid_modes_and_factory():
    with pytest.raises(ValueError):
        tiny("other")
    with pytest.raises(ValueError):
        tiny("attnres", balanced=True)
    assert tiny("message", balanced=True)(torch.zeros(1, 3, dtype=torch.long)).shape == (1, 3, 21)
