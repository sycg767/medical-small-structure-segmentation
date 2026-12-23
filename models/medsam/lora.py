"""Joint Q/V adaptation for MedSAM. Merge before using the standard adapter."""

import math

import torch
from torch import nn


class LowRankQV(nn.Module):
    """Keep SAM's fused projection and its key rows frozen."""

    def __init__(self, linear, rank, alpha):
        super().__init__()
        dim = linear.in_features
        if linear.out_features != 3 * dim or not 0 < rank <= dim:
            raise ValueError("Expected a fused QKV projection and a valid rank")
        self.base = linear.requires_grad_(False)
        self.scale = alpha / rank
        self.down = nn.Linear(dim, rank * 2, bias=False, device=linear.weight.device)
        self.q = nn.Linear(rank, dim, bias=False, device=linear.weight.device)
        self.v = nn.Linear(rank, dim, bias=False, device=linear.weight.device)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.q.weight)
        nn.init.zeros_(self.v.weight)

    def forward(self, x):
        q, k, v = self.base(x).chunk(3, dim=-1)
        a, b = self.down(x).chunk(2, dim=-1)
        return torch.cat((q + self.scale * self.q(a), k, v + self.scale * self.v(b)), dim=-1)

    @torch.no_grad()
    def merge(self):
        q, _, v = self.base.weight.chunk(3)
        a, b = self.down.weight.chunk(2)
        q.addmm_(self.q.weight, a, alpha=self.scale)
        v.addmm_(self.v.weight, b, alpha=self.scale)
        return self.base


def enable_joint(sam, depth=2, rank=8, alpha=16):
    blocks = sam.image_encoder.blocks
    if not 0 < depth <= len(blocks):
        raise ValueError("Invalid number of adapted blocks")
    sam.requires_grad_(False)
    sam.mask_decoder.requires_grad_(True)
    for block in blocks[-depth:]:
        block.attn.qkv = LowRankQV(block.attn.qkv, rank, alpha)
    return [p for p in sam.image_encoder.parameters() if p.requires_grad]


def merge_joint(sam):
    for block in sam.image_encoder.blocks:
        if isinstance(block.attn.qkv, LowRankQV):
            block.attn.qkv = block.attn.qkv.merge()
    return sam
