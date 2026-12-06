"""Small hybrid causal language model wiring.

Injected GDN modules take and return hidden states shaped [batch, sequence, width].
The optional memory module takes hidden states and token IDs and returns
updated hidden states.
"""

from collections.abc import Sequence

import torch
from torch import nn
from torch.nn import functional as F


class RMSNorm(nn.Module):
    def __init__(self, width: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + self.eps) * self.weight


class CausalSelfAttention(nn.Module):
    """Global causal attention on hidden states shaped [batch, sequence, width]."""

    def __init__(self, width: int, n_heads: int, rope_base: float = 10_000.0):
        super().__init__()
        if width % n_heads or (width // n_heads) % 2:
            raise ValueError("width must divide evenly into heads with even head width")
        self.n_heads = n_heads
        self.head_width = width // n_heads
        self.rope_base = rope_base
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.q_norm = RMSNorm(self.head_width)
        self.k_norm = RMSNorm(self.head_width)
        self.out_proj = nn.Linear(width, width, bias=False)

    def _rope(self, x: torch.Tensor) -> torch.Tensor:
        length = x.shape[-2]
        inv_freq = self.rope_base ** (
            -torch.arange(0, self.head_width, 2, device=x.device, dtype=torch.float32)
            / self.head_width
        )
        angles = torch.arange(length, device=x.device, dtype=torch.float32)[:, None] * inv_freq
        cos, sin = angles.cos().to(x.dtype)[None, None], angles.sin().to(x.dtype)[None, None]
        even, odd = x[..., 0::2], x[..., 1::2]
        return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, width = x.shape
        q, k, v = self.qkv(x).view(batch, length, 3, self.n_heads, self.head_width).unbind(2)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        q, k = self._rope(self.q_norm(q)), self._rope(self.k_norm(k))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out_proj(y.transpose(1, 2).contiguous().view(batch, length, width))


class SwiGLU(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        hidden = 8 * width // 3
        self.gate_up = nn.Linear(width, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, value = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(gate) * value)


class SequenceBlock(nn.Module):
    def __init__(self, width: int, mixer: nn.Module):
        super().__init__()
        self.mixer_norm = RMSNorm(width)
        self.mixer = mixer
        self.ffn_norm = RMSNorm(width)
        self.ffn = SwiGLU(width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.mixer(self.mixer_norm(x))
        return x + self.ffn(self.ffn_norm(x))


class RondoLM(nn.Module):
    """Prelude/core/coda LM; supply six GDN modules in logical-depth order.

    GDN order is prelude (2), core (3), coda (1). Core modules are reused on
    every loop pass; modules at distinct logical depths have independent weights.
    """

    def __init__(
        self,
        vocab_size: int,
        width: int,
        n_heads: int,
        *,
        gdn_modules: Sequence[nn.Module],
        memory: nn.Module | None = None,
        loops: int = 3,
    ):
        super().__init__()
        gdn_modules = tuple(gdn_modules)
        if vocab_size < 1 or width < 1 or n_heads < 1 or loops < 1:
            raise ValueError("vocab_size, width, n_heads, and loops must be positive")
        if len(gdn_modules) != 6 or len({id(module) for module in gdn_modules}) != 6:
            raise ValueError("provide six distinct GDN modules, one per logical GDN layer")
        self.loops = loops
        self.token_embedding = nn.Embedding(vocab_size, width)
        self.memory = memory
        self.prelude = nn.ModuleList(SequenceBlock(width, g) for g in gdn_modules[:2])
        self.core = nn.ModuleList(
            [*(SequenceBlock(width, g) for g in gdn_modules[2:5]),
             SequenceBlock(width, CausalSelfAttention(width, n_heads))]
        )
        self.coda = nn.ModuleList(
            [SequenceBlock(width, gdn_modules[5]),
             SequenceBlock(width, CausalSelfAttention(width, n_heads))]
        )
        self.final_norm = RMSNorm(width)
        self.lm_head = nn.Linear(width, vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight
        # Tied weights: the default N(0,1) embedding gives logits of std ~sqrt(width) and an initial loss in the hundreds (measured ~946 at width 1056).
        nn.init.normal_(self.token_embedding.weight, std=0.02)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Map token IDs [batch, sequence] to logits [batch, sequence, vocab]."""
        x = self.token_embedding(token_ids)
        if self.memory is not None:
            x = self.memory(x, token_ids)
        for block in self.prelude:
            x = block(x)
        prelude = x
        for loop_index in range(self.loops):
            if loop_index:
                x = x + prelude
            for block in self.core:
                x = block(x)
        for block in self.coda:
            x = block(x)
        return self.lm_head(self.final_norm(x))
