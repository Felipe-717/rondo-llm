import math

import pytest
import torch
from torch import nn

from rondo.memory import HASH_VERSION, hash_ngrams
from rondo.model import CausalSelfAttention
from rondo.optim import build_optimizer


def manual_attention(module, x):
    batch, length, width = x.shape
    q, k, v = module.qkv(x).view(batch, length, 3, module.n_heads, module.head_width).unbind(2)
    q, k, v = (value.transpose(1, 2) for value in (q, k, v))
    q, k = module._rope(module.q_norm(q)), module._rope(module.k_norm(k))
    scores = q @ k.transpose(-2, -1) / math.sqrt(module.head_width)
    mask = torch.ones(length, length, dtype=torch.bool, device=x.device).tril()
    y = scores.masked_fill(~mask, float("-inf")).softmax(dim=-1) @ v
    return module.out_proj(y.transpose(1, 2).contiguous().view(batch, length, width))


@pytest.mark.parametrize("length", [1, 2, 5, 9])
def test_attention_matches_manual_forward_and_backward(length):
    torch.manual_seed(10)
    module = CausalSelfAttention(16, 4)
    x = torch.randn(2, length, 16, requires_grad=True)
    reference_x = x.detach().clone().requires_grad_()
    actual = module(x)
    expected = manual_attention(module, reference_x)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    weight = torch.randn_like(actual)
    actual_grads = torch.autograd.grad((actual * weight).sum(), (x, *module.parameters()))
    expected_grads = torch.autograd.grad((expected * weight).sum(), (reference_x, *module.parameters()))
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-5, atol=1e-6)


def test_attention_future_does_not_change_prefix():
    torch.manual_seed(11)
    module = CausalSelfAttention(16, 4)
    x = torch.randn(2, 7, 16)
    changed = x.clone()
    changed[:, 3:] = torch.randn_like(changed[:, 3:])
    torch.testing.assert_close(module(x)[:, :3], module(changed)[:, :3], rtol=1e-5, atol=1e-6)


def old_hash_oracle(tokens, bigram_buckets, trigram_buckets, starts):
    modulus, multiplier = 2_147_483_647, 1_000_003
    bigrams, trigrams, bigram_valid, trigram_valid = [], [], [], []
    for row, row_starts in zip(tokens.tolist(), starts.tolist()):
        bi, tri, bi_valid, tri_valid = [], [], [], []
        for i, token in enumerate(row):
            previous = row[i - 1] if i >= 1 else 0
            previous_two = row[i - 2] if i >= 2 else 0
            current_hash = token % modulus
            previous_hash = previous % modulus
            previous_two_hash = previous_two % modulus
            bi.append(((previous_hash * multiplier + current_hash) % modulus) % bigram_buckets)
            tri.append((((previous_two_hash * multiplier + previous_hash) % modulus * multiplier
                         + current_hash) % modulus) % trigram_buckets)
            bi_valid.append(i > 0 and not row_starts[i])
            tri_valid.append(i > 1 and not row_starts[i] and not row_starts[i - 1])
        bigrams.append(bi)
        trigrams.append(tri)
        bigram_valid.append(bi_valid)
        trigram_valid.append(tri_valid)
    return tuple(torch.tensor(values, dtype=dtype) for values, dtype in (
        (bigrams, torch.long), (trigrams, torch.long),
        (bigram_valid, torch.bool), (trigram_valid, torch.bool),
    ))


@pytest.mark.parametrize("length", [0, 1, 2, 5])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_hash_matches_original_formula(length, dtype):
    assert HASH_VERSION == 1
    tokens = torch.tensor([[0, -1, 2_147_483_647, 17, 91],
                           [42, 5, -17, 2_000_000_000, 7]], dtype=dtype)[:, :length]
    starts = torch.tensor([[False, False, True, False, False],
                           [True, True, False, False, True]])[:, :length]
    for actual, expected in zip(hash_ngrams(tokens, 97, 89, starts),
                                old_hash_oracle(tokens, 97, 89, starts)):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_adamw_cpu_and_checkpoint_keep_current_fused_setting():
    model = nn.Embedding(8, 4)
    optimizer = build_optimizer(model, muon_lr=0.02, adamw_lr=0.001)
    assert optimizer.param_groups[0]["fused"] is False
    saved = optimizer.state_dict()
    saved["param_groups"][0]["fused"] = True
    optimizer.load_state_dict(saved)
    assert optimizer.param_groups[0]["fused"] is False
    model(torch.tensor([1, 2])).sum().backward()
    optimizer.step()
