"""Readable PyTorch reference for the causal gated delta rule."""

import torch
from torch import nn
from torch.nn import functional as F


def gated_delta_rule(q, k, v, beta, g, initial_state=None, scale=None):
    """Return outputs and final state for a sequence of gated delta updates.

    q, k: [batch, time, heads, key_dim]; v: [batch, time, heads, value_dim].
    beta and g: [batch, time, heads], with g the log decay (typically <= 0).
    State: [batch, heads, key_dim, value_dim]. Inputs are already projected;
    callers provide any key normalization and gate activations.
    """
    batch, time, heads, key_dim = q.shape
    state = q.new_zeros(batch, heads, key_dim, v.shape[-1]) if initial_state is None else initial_state
    scale = key_dim ** -0.5 if scale is None else scale
    outputs = []
    for t in range(time):
        state = state * g[:, t].exp()[..., None, None]
        prediction = torch.einsum("bhk,bhkv->bhv", k[:, t], state)
        delta = beta[:, t, :, None] * (v[:, t] - prediction)
        state = state + k[:, t, :, :, None] * delta[:, :, None, :]
        outputs.append(torch.einsum("bhk,bhkv->bhv", q[:, t] * scale, state))
    output = torch.stack(outputs, dim=1) if outputs else v.new_empty(v.shape)
    return output, state


class ReferenceGDN(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        if width % heads:
            raise ValueError("width must be divisible by heads")
        self.heads = heads
        self.head_dim = width // heads
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.gates = nn.Linear(width, 2 * heads, bias=False)
        self.output = nn.Linear(width, width, bias=False)

    def forward(self, x):
        batch, length, width = x.shape
        q, k, v = self.qkv(x).reshape(batch, length, 3, self.heads, self.head_dim).unbind(2)
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
        beta, decay = self.gates(x).reshape(batch, length, 2, self.heads).unbind(2)
        y, _ = gated_delta_rule(q, k, v, beta.sigmoid(), -F.softplus(decay))
        return self.output(y.reshape(batch, length, width))
