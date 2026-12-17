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
    def __init__(self, width: int, hidden: int | None = None):
        super().__init__()
        hidden = 8 * width // 3 if hidden is None else hidden
        self.gate_up = nn.Linear(width, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, value = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(gate) * value)


class SequenceBlock(nn.Module):
    def __init__(self, width: int, mixer: nn.Module, ffn_hidden: int | None = None):
        super().__init__()
        self.mixer_norm = RMSNorm(width)
        self.mixer = mixer
        self.ffn_norm = RMSNorm(width)
        self.ffn = SwiGLU(width, ffn_hidden)

    def forward(self, x: torch.Tensor, gain: torch.Tensor | None = None) -> torch.Tensor:
        update = self.mixer(self.mixer_norm(x))
        if gain is not None:
            # Under autocast the residual is FP32 but the mixer returns BF16.
            # Rounding gains near one to BF16 erases small learned corrections.
            update = update * gain.to(x.dtype)
        x = x + update
        return x + self.ffn(self.ffn_norm(x))

    def forward_attnres(self, blocks: list[torch.Tensor], keys: list[torch.Tensor],
                        partial: torch.Tensor | None, reads: Sequence["DepthAttention"]) -> torch.Tensor:
        """One block step under Block AttnRes; returns the updated intra-block partial sum."""
        if partial is None:
            h = reads[0](blocks, keys)
        else:
            h = reads[0]([*blocks, partial], [*keys, unit_rms(partial)])
        update = self.mixer(self.mixer_norm(h))
        partial = update if partial is None else partial + update
        h = reads[1]([*blocks, partial], [*keys, unit_rms(partial)])
        return partial + self.ffn(self.ffn_norm(h))


def unit_rms(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """RMS-normalized x in FP32, without a weight."""
    x = x.float()
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps)


class DepthAttention(nn.Module):
    """Softmax over depth with one learned pseudo-query (Kimi AttnRes, arXiv 2603.15031, eqs. 2-4 and Fig. 2).

    logits_i = query . RMSNorm(v_i); a zero query starts as a uniform average of the sources.
    Keys come precomputed as unit_rms(v_i) so a block shared by many reads is normalized once,
    and the weighted sum avoids stacking: stacked FP32 copies per read cost ~1.6 GiB at 196M.
    """

    def __init__(self, width: int):
        super().__init__()
        self.query = nn.Parameter(torch.zeros(width))
        self.norm = RMSNorm(width)

    def forward(self, sources: Sequence[torch.Tensor], keys: Sequence[torch.Tensor] | None = None) -> torch.Tensor:
        if keys is None:
            keys = [unit_rms(source, self.norm.eps) for source in sources]
        query = self.query * self.norm.weight
        weights = torch.stack([(key * query).sum(-1) for key in keys]).softmax(0)
        # FP32 mix: the embedding is FP32 and the block sums BF16 under autocast.
        return sum(weight.unsqueeze(-1) * source for weight, source in zip(weights, sources))


LOOP_MODES = ("add", "message", "attnres")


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
        ffn_hidden: int | None = None,
        loop_balance: bool = False,
        loop_mode: str = "add",
    ):
        """loop_mode: "add" re-adds the prelude to the running state (original Rondo).
        "message" restarts every pass from the prelude plus a gated message, the previous
        pass's core update (Inkling 2 Mini); the zero-initialized gate makes every pass start
        like a non-looping model. "attnres" replaces residuals with Block AttnRes: blocks are
        the embedding, the prelude, each core pass and the coda.
        """
        super().__init__()
        if loop_mode not in LOOP_MODES:
            raise ValueError(f"loop_mode must be one of {LOOP_MODES}")
        if loop_mode == "attnres" and loop_balance:
            raise ValueError("loop_balance is not defined for attnres")
        gdn_modules = tuple(gdn_modules)
        if vocab_size < 1 or width < 1 or n_heads < 1 or loops < 1:
            raise ValueError("vocab_size, width, n_heads, and loops must be positive")
        if len(gdn_modules) != 6 or len({id(module) for module in gdn_modules}) != 6:
            raise ValueError("provide six distinct GDN modules, one per logical GDN layer")
        if ffn_hidden is not None and (type(ffn_hidden) is not int or ffn_hidden < 1):
            raise ValueError("ffn_hidden must be a positive integer")
        if type(loop_balance) is not bool:
            raise ValueError("loop_balance must be boolean")
        self.loops = loops
        self.token_embedding = nn.Embedding(vocab_size, width)
        self.memory = memory
        self.prelude = nn.ModuleList(SequenceBlock(width, g, ffn_hidden) for g in gdn_modules[:2])
        self.core = nn.ModuleList(
            [*(SequenceBlock(width, g, ffn_hidden) for g in gdn_modules[2:5]),
             SequenceBlock(width, CausalSelfAttention(width, n_heads), ffn_hidden)]
        )
        self.coda = nn.ModuleList(
            [SequenceBlock(width, gdn_modules[5], ffn_hidden),
             SequenceBlock(width, CausalSelfAttention(width, n_heads), ffn_hidden)]
        )
        # One vector per (budget, pass), ordered (1,1), (2,1), (2,2), ...
        # Separate vectors keep unused budgets out of AdamW updates.
        self.loop_balance = nn.ParameterList(
            nn.Parameter(torch.zeros(width)) for _ in range(loops * (loops + 1) // 2)
        ) if loop_balance else None
        self.loop_mode = loop_mode
        # One per-channel gate per pass after the first.
        self.loop_message = nn.ParameterList(
            nn.Parameter(torch.zeros(width)) for _ in range(loops - 1)
        ) if loop_mode == "message" else None
        if loop_mode == "attnres":
            def reads(blocks):  # two reads (mixer, FFN) per SequenceBlock
                return nn.ModuleList(DepthAttention(width) for _ in range(2 * blocks))
            self.prelude_reads = reads(len(self.prelude))
            # Separate queries per pass: the shared core may need a different mix on each pass.
            self.core_reads = nn.ModuleList(reads(len(self.core)) for _ in range(loops))
            self.coda_reads = reads(len(self.coda))
            self.output_read = DepthAttention(width)
        self.final_norm = RMSNorm(width)
        self.lm_head = nn.Linear(width, vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight
        # Tied weights: the default N(0,1) embedding gives logits of std ~sqrt(width) and an initial loss in the hundreds (measured ~946 at width 1056).
        nn.init.normal_(self.token_embedding.weight, std=0.02)

    def forward_features(self, token_ids: torch.Tensor, *, loops: int | None = None) -> torch.Tensor:
        budget = self.loops if loops is None else loops
        if type(budget) is not int or not 1 <= budget <= self.loops:
            raise ValueError(f"loops must be an integer between 1 and {self.loops}")
        x = self.token_embedding(token_ids)
        if self.memory is not None:
            x = self.memory(x, token_ids)
        if self.loop_mode == "attnres":
            return self.final_norm(self._attnres_features(x, budget))
        for block in self.prelude:
            x = block(x)
        prelude = x
        for loop_index in range(budget):
            if loop_index and self.loop_message is not None:
                x = prelude + self.loop_message[loop_index - 1] * (x - pass_input)
            elif loop_index:
                x = x + prelude
            pass_input = x
            if self.loop_balance is None:
                for block in self.core:
                    x = block(x)
            else:
                # Modulate only the mixer residuals. For each channel,
                # 3 * gdn_gain + attn_gain = 4. This does not constrain norms.
                offset = budget * (budget - 1) // 2 + loop_index
                delta = self.loop_balance[offset].tanh()
                gdn_gain, attn_gain = 1 - delta / 3, 1 + delta
                for index, block in enumerate(self.core):
                    x = block(x, attn_gain if index == 3 else gdn_gain)
        for block in self.coda:
            x = block(x)
        return self.final_norm(x)

    def _attnres_features(self, embedded: torch.Tensor, budget: int) -> torch.Tensor:
        blocks, keys = [embedded], [unit_rms(embedded)]

        def run(stack, reads):
            partial = None
            for index, block in enumerate(stack):
                partial = block.forward_attnres(blocks, keys, partial, reads[2 * index:2 * index + 2])
            blocks.append(partial)
            keys.append(unit_rms(partial))

        run(self.prelude, self.prelude_reads)
        for loop_index in range(budget):
            run(self.core, self.core_reads[loop_index])
        run(self.coda, self.coda_reads)
        return self.output_read(blocks, keys)

    def forward(self, token_ids: torch.Tensor, *, loops: int | None = None,
                last_only: bool = False) -> torch.Tensor:
        """Score the sequence or its last position at the requested depth."""
        features = self.forward_features(token_ids, loops=loops)
        return self.lm_head(features[:, -1:] if last_only else features)
