from importlib.metadata import PackageNotFoundError, version

import pytest
import torch
import torch.nn.functional as F

from rondo.fla_gdn import FLA_VERSION
from rondo.gdn import gated_delta_rule


def _require_fla_bf16_cuda():
    if not torch.cuda.is_available():
        pytest.skip("FLA BF16 checks require a CUDA GPU")
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        pytest.skip("FLA BF16 checks require GPU bfloat16 support")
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


def test_fla_bf16_causal_finite_forward_backward_matches_fp32_reference():
    chunk_gated_delta_rule = _require_fla_bf16_cuda()
    torch.manual_seed(41)
    batch, time, heads, key_dim, value_dim = 2, 70, 2, 16, 16
    full_precision = (
        F.normalize(torch.randn(batch, time, heads, key_dim, device="cuda"), dim=-1),
        F.normalize(torch.randn(batch, time, heads, key_dim, device="cuda"), dim=-1),
        torch.randn(batch, time, heads, value_dim, device="cuda"),
        0.1 + 0.8 * torch.rand(batch, time, heads, device="cuda"),
        -0.2 * torch.rand(batch, time, heads, device="cuda"),
        torch.randn(batch, heads, key_dim, value_dim, device="cuda") * 0.1,
    )
    fla_inputs = [value.to(torch.bfloat16).detach().requires_grad_() for value in full_precision]
    reference_inputs = [value.detach().float().requires_grad_() for value in fla_inputs]
    q, k, v, beta, g, initial_state = reference_inputs
    reference_output, reference_state = gated_delta_rule(
        q, k, v, beta, g, initial_state=initial_state
    )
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

    assert fla_output.dtype == torch.bfloat16
    assert fla_state.dtype == torch.float32
    assert torch.isfinite(fla_output).all()
    assert torch.isfinite(fla_state).all()
    torch.testing.assert_close(fla_output.float(), reference_output, rtol=5e-2, atol=1e-2)
    torch.testing.assert_close(fla_state.float(), reference_state, rtol=5e-2, atol=1e-2)

    output_weight = torch.randn_like(reference_output)
    state_weight = torch.randn_like(reference_state)
    reference_loss = (reference_output * output_weight).sum() + (reference_state * state_weight).sum()
    fla_loss = (fla_output.float() * output_weight).sum() + (fla_state.float() * state_weight).sum()
    reference_grads = torch.autograd.grad(reference_loss, reference_inputs)
    fla_grads = torch.autograd.grad(fla_loss, fla_inputs)
    for actual, expected in zip(fla_grads, reference_grads):
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual.float(), expected, rtol=1e-1, atol=2e-2)

    cutoff = 33
    changed_future = [value.detach().clone() for value in fla_inputs]
    for value in changed_future[:5]:
        value[:, cutoff:] = torch.randn_like(value[:, cutoff:])
    changed_output, _ = chunk_gated_delta_rule(
        *changed_future[:3],
        changed_future[4],
        changed_future[3],
        initial_state=changed_future[5],
        output_final_state=True,
    )
    torch.testing.assert_close(fla_output[:, :cutoff], changed_output[:, :cutoff], rtol=0, atol=0)
