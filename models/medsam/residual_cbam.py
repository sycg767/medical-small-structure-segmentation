"""Residual Convolutional Block Attention Module (Residual CBAM) for Joint-LoRA MedSAM.

Reference:
    Woo et al., "CBAM: Convolutional Block Attention Module", ECCV 2018 (arXiv:1807.06521).

Architecture (inserted once between Image Encoder output [B, 256, 64, 64] and Mask Decoder):
    1. Channel Attention: Shared 1x1 MLP (256 -> 16 -> 256, bias=False, ReLU) on AvgPool + MaxPool -> Sigmoid.
       Params: 256*16 + 16*256 = 8,192.
    2. Spatial Attention: Conv2d(2, 1, kernel_size=7, padding=3, bias=False) on [Mean, Max] -> Sigmoid.
       Params: 2*1*7*7 = 98.
    3. Residual Connection: F_out = F + gamma * Fs, where gamma = nn.Parameter(torch.zeros(1)).
       Params: 1.
    Total parameters: 8,291. No BatchNorm, Dropout, or extra normalization layers.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from models.medsam.lora import enable_joint, merge_joint


class ChannelAttention(nn.Module):
    def __init__(self, channels: int = 256, reduction: int = 16) -> None:
        super().__init__()
        if channels % reduction != 0:
            raise ValueError(f"channels ({channels}) must be divisible by reduction ({reduction})")
        mid = channels // reduction
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc1 = nn.Conv2d(channels, mid, kernel_size=1, bias=False)
        self.relu = nn.ReLU(inplace=False)
        self.fc2 = nn.Conv2d(mid, channels, kernel_size=1, bias=False)

    def _mlp(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.relu(self.fc1(x)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self._mlp(self.avg_pool(x)) + self._mlp(self.max_pool(x)))


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean_out = x.mean(dim=1, keepdim=True)
        max_out = x.amax(dim=1, keepdim=True)
        return torch.sigmoid(self.conv(torch.cat((mean_out, max_out), dim=1)))


class ResidualCBAM(nn.Module):
    """Residual CBAM: F_out = F + gamma * (Ms(Mc(F) * F) * (Mc(F) * F))."""

    def __init__(self, channels: int = 256, reduction: int = 16, spatial_kernel: int = 7) -> None:
        super().__init__()
        self.channel_attention = ChannelAttention(channels=channels, reduction=reduction)
        self.spatial_attention = SpatialAttention(kernel_size=spatial_kernel)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(
        self, x: torch.Tensor, *, return_attn: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        mc = self.channel_attention(x)
        fc = mc * x
        ms = self.spatial_attention(fc)
        fs = ms * fc
        out = x + self.gamma * fs
        if return_attn:
            return out, {"mc": mc, "ms": ms, "fs": fs}
        return out


def attach_residual_cbam(
    sam: nn.Module,
    *,
    channels: int = 256,
    reduction: int = 16,
    spatial_kernel: int = 7,
    init_seed: int = 7777,
) -> ResidualCBAM:
    """Attach ResidualCBAM to `sam` with isolated RNG so LoRA/data RNG streams remain untouched."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(init_seed)
        cbam = ResidualCBAM(channels=channels, reduction=reduction, spatial_kernel=spatial_kernel)
    sam.residual_cbam = cbam
    return cbam


def enable_joint_with_residual_cbam(
    sam: nn.Module,
    *,
    depth: int = 12,
    rank: int = 8,
    alpha: int = 16,
    cbam_init_seed: int = 7777,
) -> dict[str, int]:
    """Apply identical Joint-LoRA adaptation and attach ResidualCBAM with isolated RNG."""
    enable_joint(sam, depth=depth, rank=rank, alpha=alpha)
    cbam = attach_residual_cbam(sam, channels=256, reduction=16, spatial_kernel=7, init_seed=cbam_init_seed)
    cbam.requires_grad_(True)
    n_cbam = sum(p.numel() for p in cbam.parameters())
    n_train = sum(p.numel() for p in sam.parameters() if p.requires_grad)
    n_frozen = sum(p.numel() for p in sam.parameters() if not p.requires_grad)
    return {"cbam_params": n_cbam, "trainable_params": n_train, "frozen_params": n_frozen}


def merge_joint_preserving_cbam(sam: nn.Module) -> nn.Module:
    """Merge LoRA Q/V weights into base linear layers while explicitly preserving ResidualCBAM."""
    if not hasattr(sam, "residual_cbam") or not isinstance(sam.residual_cbam, ResidualCBAM):
        raise ValueError("Model does not have an attached ResidualCBAM module")
    cbam_ref = sam.residual_cbam
    merge_joint(sam)
    if getattr(sam, "residual_cbam", None) is not cbam_ref:
        raise RuntimeError("ResidualCBAM was unexpectedly lost during LoRA merge")
    return sam
