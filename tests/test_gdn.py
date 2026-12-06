import torch

from rondo.gdn import gated_delta_rule


def test_scalar_updates_include_decay_and_delta_correction():
    q = torch.ones(1, 2, 1, 1, dtype=torch.double)
    k = q.clone()
    v = torch.tensor([2.0, 4.0], dtype=torch.double).reshape(1, 2, 1, 1)
    beta = torch.full((1, 2, 1), 0.5, dtype=torch.double)
    g = torch.tensor([0.0, 0.5], dtype=torch.double).reshape(1, 2, 1).log()
    output, state = gated_delta_rule(q, k, v, beta, g)
    torch.testing.assert_close(output.flatten(), torch.tensor([1.0, 2.25], dtype=torch.double))
    torch.testing.assert_close(state.flatten(), torch.tensor([2.25], dtype=torch.double))


def test_causality_and_streaming_state():
    torch.manual_seed(0)
    q, k = [torch.randn(2, 5, 2, 3, dtype=torch.double) for _ in range(2)]
    v = torch.randn(2, 5, 2, 4, dtype=torch.double)
    beta = torch.rand(2, 5, 2, dtype=torch.double)
    g = -torch.rand(2, 5, 2, dtype=torch.double)
    inputs = (q, k, v, beta, g)
    full, final = gated_delta_rule(*inputs)
    prefix, state = gated_delta_rule(*(x[:, :3] for x in inputs))
    suffix, streamed_final = gated_delta_rule(*(x[:, 3:] for x in inputs), initial_state=state)
    torch.testing.assert_close(prefix, full[:, :3])
    torch.testing.assert_close(torch.cat((prefix, suffix), dim=1), full)
    torch.testing.assert_close(streamed_final, final)
    changed = tuple(torch.cat((x[:, :3], x[:, 3:] + 1), dim=1) for x in inputs)
    torch.testing.assert_close(gated_delta_rule(*changed)[0][:, :3], prefix)


def test_gradients_include_inputs_and_initial_state():
    torch.manual_seed(1)
    inputs = [torch.randn(*shape, dtype=torch.double, requires_grad=True) for shape in (
        (1, 3, 1, 2), (1, 3, 1, 2), (1, 3, 1, 2),
        (1, 3, 1), (1, 3, 1), (1, 1, 2, 2),
    )]
    assert torch.autograd.gradcheck(gated_delta_rule, tuple(inputs))


def test_empty_sequence_preserves_state():
    q = torch.empty(1, 0, 2, 3)
    v = torch.empty(1, 0, 2, 4)
    gates = torch.empty(1, 0, 2)
    state = torch.randn(1, 2, 3, 4)
    output, final = gated_delta_rule(q, q, v, gates, gates, initial_state=state)
    assert output.shape == v.shape
    torch.testing.assert_close(final, state)
