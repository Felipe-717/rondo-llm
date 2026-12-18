"""Production GDN mixer backed by Flash Linear Attention (FLA)."""

from importlib.metadata import PackageNotFoundError, version

import torch
from torch import Tensor, nn

FLA_VERSION = "0.5.2"


class FLAGDN(nn.Module):
    """FLA GatedDeltaNet with Rondo's [batch, time, width] mixer interface.

    This has its own FLA parameters and is not checkpoint-compatible with
    ``ReferenceGDN``. Install ``flash-linear-attention[cuda]==0.5.2`` on Linux.
    """

    def __init__(self, width: int, heads: int):
        super().__init__()
        if width < 1 or heads < 1 or width % heads:
            raise ValueError("width and heads must be positive, with width divisible by heads")
        try:
            installed = version("flash-linear-attention")
        except PackageNotFoundError as error:
            raise ImportError(f"install flash-linear-attention=={FLA_VERSION} with its CUDA extra") from error
        if installed != FLA_VERSION:
            raise RuntimeError(f"Rondo targets flash-linear-attention=={FLA_VERSION}, found {installed}")

        from fla.layers.gated_deltanet import GatedDeltaNet

        self.width = width
        self.layer = GatedDeltaNet(
            hidden_size=width,
            num_heads=heads,
            head_dim=width // heads,
            mode="chunk",
        )

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 3 or x.shape[-1] != self.width:
            raise ValueError(f"expected [batch, time, {self.width}] input")
        # FLA picks fused_recurrent (no backward) for eval inputs of <=64 tokens; GRPO
        # needs gradients in eval mode. The layer's flag only selects the kernel.
        training = self.layer.training
        self.layer.training = training or torch.is_grad_enabled()
        try:
            output, _, _ = self.layer(x, use_cache=False)
        finally:
            self.layer.training = training
        return output
