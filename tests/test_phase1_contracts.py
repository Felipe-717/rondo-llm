"""CPU contract checks for Phase 1 gaps: state threading, causality at every
position, logical-depth independence, and full gradient coverage.

Every test here runs on CPU with the reference GDN or a causal CPU stand-in for
FLAGDN. FLA-backed behavior stays in tests/test_fla_gdn.py and tests/test_fla_bf16.py.
"""

import sys
import types

import torch
from torch import nn
from torch.nn import functional as F

from rondo.factory import build_production_model
from rondo.gdn import ReferenceGDN, gated_delta_rule
from rondo.memory import HashedNgramMemory
from rondo.model import RondoLM

VOCAB = 31


def make_hybrid(loops=2):
    return RondoLM(
        VOCAB, 16, 4,
        gdn_modules=[ReferenceGDN(16, 4) for _ in range(6)],
        memory=HashedNgramMemory(16, 13, 17, 5),
        loops=loops,
    )


def test_recurrence_token_by_token_state_threading_matches_full_sequence():
    torch.manual_seed(11)
    inputs = (
        torch.randn(2, 6, 2, 3, dtype=torch.double),
        torch.randn(2, 6, 2, 3, dtype=torch.double),
        torch.randn(2, 6, 2, 4, dtype=torch.double),
        torch.rand(2, 6, 2, dtype=torch.double),
        -torch.rand(2, 6, 2, dtype=torch.double),
    )
    full, final = gated_delta_rule(*inputs)
    state = None
    steps = []
    for t in range(inputs[0].shape[1]):
        output, state = gated_delta_rule(*(x[:, t:t + 1] for x in inputs), initial_state=state)
        steps.append(output)
    torch.testing.assert_close(torch.cat(steps, dim=1), full)
    torch.testing.assert_close(state, final)


def test_recurrence_uneven_chunk_boundaries_match_full_sequence():
    torch.manual_seed(12)
    inputs = (
        torch.randn(1, 6, 2, 3, dtype=torch.double),
        torch.randn(1, 6, 2, 3, dtype=torch.double),
        torch.randn(1, 6, 2, 4, dtype=torch.double),
        torch.rand(1, 6, 2, dtype=torch.double),
        -torch.rand(1, 6, 2, dtype=torch.double),
    )
    full, final = gated_delta_rule(*inputs)
    state = None
    outputs = []
    for start, stop in ((0, 1), (1, 3), (3, 6)):
        output, state = gated_delta_rule(*(x[:, start:stop] for x in inputs), initial_state=state)
        outputs.append(output)
    torch.testing.assert_close(torch.cat(outputs, dim=1), full)
    torch.testing.assert_close(state, final)


def test_reference_gdn_keeps_no_hidden_state_between_calls():
    torch.manual_seed(13)
    module = ReferenceGDN(8, 2).double()
    first_input = torch.randn(1, 4, 8, dtype=torch.double)
    other_input = torch.randn(1, 4, 8, dtype=torch.double)
    first = module(first_input)
    module(other_input)
    torch.testing.assert_close(module(first_input), first)


def test_hybrid_logits_match_full_sequence_at_every_position():
    torch.manual_seed(14)
    model = make_hybrid(loops=3).eval()
    tokens = torch.randint(0, VOCAB, (2, 9))
    with torch.no_grad():
        full = model(tokens)
        for t in range(tokens.shape[1]):
            torch.testing.assert_close(model(tokens[:, :t + 1])[:, -1], full[:, t])


def test_hybrid_prefix_is_invariant_to_suffix_at_every_cut():
    torch.manual_seed(15)
    model = make_hybrid(loops=2).eval()
    tokens = torch.randint(0, VOCAB, (2, 9))
    with torch.no_grad():
        full = model(tokens)
        for cut in range(tokens.shape[1] - 1):
            changed = tokens.clone()
            changed[:, cut + 1:] = torch.randint(0, VOCAB, changed[:, cut + 1:].shape)
            torch.testing.assert_close(model(changed)[:, :cut + 1], full[:, :cut + 1])


def test_gdn_modules_are_distinct_per_logical_depth_and_core_runs_each_loop():
    loops = 3
    model = RondoLM(VOCAB, 16, 4, gdn_modules=[ReferenceGDN(16, 4) for _ in range(6)], loops=loops)
    mixers = [block.mixer for block in (*model.prelude, *model.core[:3], model.coda[0])]
    assert len({id(m) for m in mixers}) == 6

    param_sets = [{id(p) for p in m.parameters()} for m in mixers]
    for i in range(6):
        for j in range(i + 1, 6):
            assert not (param_sets[i] & param_sets[j]), (i, j)

    calls = {id(m): 0 for m in mixers}
    hooks = [m.register_forward_hook(lambda mod, _in, _out: calls.__setitem__(id(mod), calls[id(mod)] + 1))
             for m in mixers]
    model(torch.randint(0, VOCAB, (1, 5)))
    for hook in hooks:
        hook.remove()
    assert [calls[id(m)] for m in mixers] == [1, 1, loops, loops, loops, 1]


def test_every_hybrid_parameter_receives_finite_nonzero_gradient():
    torch.manual_seed(16)
    model = make_hybrid(loops=2)
    tokens = torch.randint(0, VOCAB, (2, 9))
    loss = F.cross_entropy(model(tokens).reshape(-1, VOCAB), tokens.roll(-1, dims=1).reshape(-1))
    loss.backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert parameter.grad.abs().sum() > 0, name


def test_production_wiring_is_causal_and_reaches_every_parameter(monkeypatch):
    class CausalStandInFLAGDN(nn.Module):
        """CPU stand-in for FLAGDN: a running mean over time, so it is causal but not position-wise."""

        def __init__(self, width, heads):
            super().__init__()
            self.projection = nn.Linear(width, width, bias=False)

        def forward(self, x):
            hidden = self.projection(x)
            steps = torch.arange(1, x.shape[1] + 1, dtype=hidden.dtype, device=hidden.device)
            return hidden.cumsum(dim=1) / steps[None, :, None]

    monkeypatch.setitem(sys.modules, "rondo.fla_gdn", types.SimpleNamespace(FLAGDN=CausalStandInFLAGDN))
    config = dict(vocab_size=VOCAB, width=8, n_heads=2, loops=3, context_length=16,
                  bigram_buckets=17, trigram_buckets=19, memory_dim=5)
    torch.manual_seed(17)
    model = build_production_model(config)
    tokens = torch.randint(0, VOCAB, (2, 10))
    changed = tokens.clone()
    changed[:, 6:] = (changed[:, 6:] + 1) % VOCAB
    model.eval()
    with torch.no_grad():
        torch.testing.assert_close(model(tokens)[:, :6], model(changed)[:, :6])

    model.train()
    loss = F.cross_entropy(model(tokens).reshape(-1, VOCAB), tokens.roll(-1, dims=1).reshape(-1))
    loss.backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert parameter.grad.abs().sum() > 0, name
