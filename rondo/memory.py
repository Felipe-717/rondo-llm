"""Hashed causal bigram and trigram memory."""

import torch
from torch import nn


HASH_VERSION = 1
_HASH_MODULUS = 2_147_483_647
_HASH_MULTIPLIER = 1_000_003


def hash_ngrams(token_ids, bigram_buckets, trigram_buckets, document_starts=None):
    """Return bucket indices and validity masks for causal bigrams/trigrams."""
    if token_ids.ndim != 2 or token_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("token_ids must be an int32 or int64 tensor of shape (batch, time)")
    if bigram_buckets <= 0 or trigram_buckets <= 0:
        raise ValueError("bucket counts must be positive")
    if document_starts is not None and (
        document_starts.shape != token_ids.shape
        or document_starts.dtype != torch.bool
        or document_starts.device != token_ids.device
    ):
        raise ValueError("document_starts must be a bool tensor matching token_ids")

    tokens = token_ids.to(torch.long)
    starts = torch.zeros_like(tokens, dtype=torch.bool)
    if document_starts is not None:
        starts |= document_starts
    if tokens.shape[1] == 0:
        empty = torch.empty_like(tokens)
        return empty, empty, starts, starts
    starts[:, 0] = True

    previous = torch.cat((torch.zeros_like(tokens[:, :1]), tokens[:, :-1]), dim=1)
    previous_two = torch.cat((torch.zeros_like(tokens[:, :2]), tokens[:, :-2]), dim=1)
    previous_start = torch.cat((torch.ones_like(starts[:, :1]), starts[:, :-1]), dim=1)
    bigram_valid = ~starts
    trigram_valid = bigram_valid & ~previous_start

    current_hash = tokens.remainder(_HASH_MODULUS)
    previous_hash = previous.remainder(_HASH_MODULUS)
    previous_two_hash = previous_two.remainder(_HASH_MODULUS)
    bigram_hash = (previous_hash * _HASH_MULTIPLIER + current_hash).remainder(_HASH_MODULUS)
    trigram_hash = (
        (previous_two_hash * _HASH_MULTIPLIER + previous_hash).remainder(_HASH_MODULUS)
        * _HASH_MULTIPLIER
        + current_hash
    ).remainder(_HASH_MODULUS)
    return (
        bigram_hash.remainder(bigram_buckets),
        trigram_hash.remainder(trigram_buckets),
        bigram_valid,
        trigram_valid,
    )


class HashedNgramMemory(nn.Module):
    """Add gated, hash-retrieved bigram and trigram features to hidden states."""

    def __init__(
        self,
        width: int,
        bigram_buckets: int,
        trigram_buckets: int,
        memory_dim: int | None = None,
        enabled: bool = True,
    ):
        super().__init__()
        if width <= 0 or bigram_buckets <= 0 or trigram_buckets <= 0:
            raise ValueError("width and bucket counts must be positive")
        memory_dim = width if memory_dim is None else memory_dim
        if memory_dim <= 0:
            raise ValueError("memory_dim must be positive")
        self.width = width
        self.bigram_buckets = bigram_buckets
        self.trigram_buckets = trigram_buckets
        self.enabled = enabled
        self.register_buffer("hash_version", torch.tensor(HASH_VERSION, dtype=torch.int64))
        self.bigram_embedding = nn.Embedding(bigram_buckets, memory_dim)
        self.trigram_embedding = nn.Embedding(trigram_buckets, memory_dim)
        self.memory_projection = nn.Linear(2 * memory_dim, width, bias=False)
        self.gate = nn.Linear(width, 1)

    def forward(self, x, token_ids, document_starts=None):
        if x.ndim != 3 or x.shape[-1] != self.width:
            raise ValueError("expected x of shape (batch, time, width)")
        if token_ids.shape != x.shape[:2] or token_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("token_ids must be an int32 or int64 tensor matching x's batch and time")
        if token_ids.device != x.device:
            raise ValueError("x and token_ids must be on the same device")
        if document_starts is not None and (
            document_starts.shape != token_ids.shape
            or document_starts.dtype != torch.bool
            or document_starts.device != token_ids.device
        ):
            raise ValueError("document_starts must be a bool tensor matching token_ids")
        if not self.enabled or x.shape[1] == 0:
            return x

        bigram_ids, trigram_ids, bigram_valid, trigram_valid = hash_ngrams(
            token_ids, self.bigram_buckets, self.trigram_buckets, document_starts
        )
        bigram = self.bigram_embedding(bigram_ids) * bigram_valid.unsqueeze(-1)
        trigram = self.trigram_embedding(trigram_ids) * trigram_valid.unsqueeze(-1)
        memory = self.memory_projection(torch.cat((bigram, trigram), dim=-1))
        return x + torch.sigmoid(self.gate(x)) * memory
