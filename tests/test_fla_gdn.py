import sys
import types
from importlib.metadata import PackageNotFoundError, version

import pytest
import torch
import torch.nn.functional as F

from rondo.fla_gdn import FLA_VERSION, FLAGDN
from rondo.gdn import gated_delta_rule
from rondo.model import RondoLM


def _require_fla_cuda():
    if not torch.cuda.is_available():
        pytest.skip("FLA integration checks require a CUDA GPU")
    try:
        installed = version("flash-linear-attention")
    except PackageNotFoundError:
        pytest.skip(f"optional flash-linear-attention=={FLA_VERSION} is not installed")
    if installed != FLA_VERSION:
        pytest.skip(f"checks target flash-linear-attention=={FLA_VERSION}; found {installed}")
    try:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    except ImportError as error:
        pytest.fail(f"FLA is installed but its CUDA recurrence cannot be imported: {error}")
    return chunk_gated_delta_rule


@pytest.mark.parametrize("width,heads", [(0, 1), (8, 0), (7, 2)])
def test_invalid_dimensions_fail_before_loading_fla(width, heads):
    with pytest.raises(ValueError, match="width and heads"):
        FLAGDN(width, heads)


def test_fla_adapter_contract_on_cpu_without_installing_fla(monkeypatch):
    class FakeGatedDeltaNet(torch.nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            self.kwargs = kwargs

        def forward(self, x, use_cache):
            assert use_cache is False
            return x + 1, None, None

    for name in ("fla", "fla.layers"):
        module = types.ModuleType(name)
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)
    gdn_module = types.ModuleType("fla.layers.gated_deltanet")
    gdn_module.GatedDeltaNet = FakeGatedDeltaNet
    monkeypatch.setitem(sys.modules, "fla.layers.gated_deltanet", gdn_module)
    monkeypatch.setattr("rondo.fla_gdn.version", lambda _: FLA_VERSION)

    mixer = FLAGDN(8, 2)
    hidden_states = torch.randn(2, 3, 8)
    torch.testing.assert_close(mixer(hidden_states), hidden_states + 1)
    assert mixer.layer.kwargs == {"hidden_size": 8, "num_heads": 2, "head_dim": 4, "mode": "chunk"}
    with pytest.raises(ValueError, match=r"expected \[batch, time, 8\]"):
        mixer(torch.randn(2, 3, 7))


def test_fla_layers_fit_rondo_mixer_contract_and_are_independent():
    _require_fla_cuda()
    width, heads = 64, 4
    mixers = [FLAGDN(width, heads) for _ in range(6)]
    assert len({id(mixer.layer) for mixer in mixers}) == 6
    parameter_ids = [id(parameter) for mixer in mixers for parameter in mixer.parameters()]
    assert len(parameter_ids) == len(set(parameter_ids))

    model = RondoLM(19, width, heads, gdn_modules=mixers, loops=2).cuda().train()
    tokens = torch.randint(0, 19, (2, 9), device="cuda")
    changed = tokens.clone()
    changed[:, 5:] = (changed[:, 5:] + 1) % 19
    logits = model(tokens)
    torch.testing.assert_close(logits[:, :5], model(changed)[:, :5], rtol=2e-3, atol=2e-3)
    loss = logits.float().square().mean()
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(parameter.grad).all() for parameter in model.parameters() if parameter.grad is not None)


def test_candidate_fla_head_dimension_forward_backward():
    _require_fla_cuda()
    mixer = FLAGDN(1056, 16).cuda().train()
    inputs = torch.randn(1, 8, 1056, device="cuda", requires_grad=True)
    output = mixer(inputs)
    output.square().mean().backward()
    assert torch.isfinite(output).all()
    assert inputs.grad is not None and torch.isfinite(inputs.grad).all()


def test_fla_recurrence_matches_reference_outputs_state_and_input_gradients():
    chunk_gated_delta_rule = _require_fla_cuda()
    torch.manual_seed(23)
    batch, time, heads, key_dim, value_dim = 2, 70, 2, 16, 16
    bases = (
        F.normalize(torch.randn(batch, time, heads, key_dim, device="cuda"), dim=-1),
        F.normalize(torch.randn(batch, time, heads, key_dim, device="cuda"), dim=-1),
        torch.randn(batch, time, heads, value_dim, device="cuda"),
        0.1 + 0.8 * torch.rand(batch, time, heads, device="cuda"),
        -0.2 * torch.rand(batch, time, heads, device="cuda"),
        torch.randn(batch, heads, key_dim, value_dim, device="cuda") * 0.1,
    )
    reference_inputs = [value.detach().requires_grad_() for value in bases]
    fla_inputs = [value.detach().clone().requires_grad_() for value in bases]
    q, k, v, beta, g, initial_state = reference_inputs
    reference_output, reference_state = gated_delta_rule(q, k, v, beta, g, initial_state=initial_state)
    q_fla, k_fla, v_fla, beta_fla, g_fla, initial_state_fla = fla_inputs
    fla_output, fla_state = chunk_gated_delta_rule(
        q_fla,
        k_fla,
        v_fla,
        g_fla,
        beta_fla,
        initial_state=initial_state_fla,
        output_final_state=True,
    )
    torch.testing.assert_close(fla_output, reference_output, rtol=2e-3, atol=3e-4)
    torch.testing.assert_close(fla_state, reference_state, rtol=2e-3, atol=3e-4)

    output_weight = torch.randn_like(reference_output)
    state_weight = torch.randn_like(reference_state)
    reference_loss = (reference_output * output_weight).sum() + (reference_state * state_weight).sum()
    fla_loss = (fla_output * output_weight).sum() + (fla_state * state_weight).sum()
    reference_grads = torch.autograd.grad(reference_loss, reference_inputs)
    fla_grads = torch.autograd.grad(fla_loss, fla_inputs)
    for actual, expected in zip(fla_grads, reference_grads):
        torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-3)


def test_fla_recurrence_carries_state_across_chunks():
    chunk_gated_delta_rule = _require_fla_cuda()
    torch.manual_seed(29)
    q, k = (F.normalize(torch.randn(1, 10, 2, 16, device="cuda"), dim=-1) for _ in range(2))
    v = torch.randn(1, 10, 2, 16, device="cuda")
    beta = torch.rand(1, 10, 2, device="cuda")
    g = -0.2 * torch.rand(1, 10, 2, device="cuda")
    full, full_state = chunk_gated_delta_rule(q, k, v, g, beta, output_final_state=True)
    prefix, state = chunk_gated_delta_rule(q[:, :5], k[:, :5], v[:, :5], g[:, :5], beta[:, :5], output_final_state=True)
    suffix, streamed_state = chunk_gated_delta_rule(
        q[:, 5:], k[:, 5:], v[:, 5:], g[:, 5:], beta[:, 5:], initial_state=state, output_final_state=True
    )
    torch.testing.assert_close(torch.cat((prefix, suffix), dim=1), full, rtol=2e-3, atol=3e-4)
    torch.testing.assert_close(streamed_state, full_state, rtol=2e-3, atol=3e-4)


def test_short_eval_input_still_backpropagates():
    # GRPO trains in eval mode; FLA would pick fused_recurrent (no backward) for <=64 tokens.
    _require_fla_cuda()
    mixer = FLAGDN(64, 2).cuda().eval()
    x = torch.randn(2, 12, 64, device="cuda", requires_grad=True)
    mixer(x).sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all() and not mixer.layer.training
    with torch.no_grad():
        assert mixer(x).shape == x.shape
