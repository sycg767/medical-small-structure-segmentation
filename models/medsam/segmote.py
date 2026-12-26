"""SegMoTE (CVPR 2026 Oral) adaptation for MedSAM ViT-B.

Implements:
1. PPT (Progressive Prompt Tokenization / AttnPoolTokens): feature-conditioned
   prompt tokens for fully automatic, box-free medical image segmentation.
2. MoTE (Token-Level Mixture of Experts): learnable expert tokens with noisy
   top-k routing and CV^2 load-balancing loss inside SAM's Mask Decoder.
3. Early ViT Intermediate Feature Fusion: fuses first global-attention ViT block
   features (64x64x768) with upscaled decoder features (256x256x32) to preserve
   fine small-structure boundaries (vessels, FAZ, micro-fluid, nerves).
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from models.medsam.lora import LowRankQV


class LayerNorm2d(nn.Module):
    def __init__(self, num_channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


class DecoderMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, num_layers: int = 3) -> None:
        super().__init__()
        dims = [input_dim] + [hidden_dim] * (num_layers - 1) + [output_dim]
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))

    def forward(self, x: Tensor) -> Tensor:
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < len(self.layers) - 1 else layer(x)
        return x


class AttnPoolTokens(nn.Module):
    """PPT module: pools 2D image embeddings into adaptive sparse prompt tokens."""

    def __init__(self, channels: int = 256, token_size: int = 4, num_heads: int = 8, use_posenc: bool = True) -> None:
        super().__init__()
        self.token_size = token_size
        self.query = nn.Parameter(torch.randn(token_size, channels) * 0.02)
        self.attn = nn.MultiheadAttention(embed_dim=channels, num_heads=num_heads, batch_first=True)
        self.ln_in = nn.LayerNorm(channels)
        self.ln_out = nn.LayerNorm(channels)
        self.use_posenc = use_posenc
        if use_posenc:
            self.pos_proj = nn.Linear(2, channels)
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels * 4),
            nn.GELU(),
            nn.Linear(channels * 4, channels),
        )

    def _build_2d_pos(self, h: int, w: int, device: torch.device, dtype: torch.dtype) -> Tensor:
        ys, xs = torch.meshgrid(
            torch.linspace(-1.0, 1.0, h, device=device, dtype=dtype),
            torch.linspace(-1.0, 1.0, w, device=device, dtype=dtype),
            indexing="ij",
        )
        coord = torch.stack([xs, ys], dim=-1).view(h * w, 2)
        return self.pos_proj(coord)

    def forward(self, x: Tensor) -> Tensor:
        b, _, h, w = x.shape
        feats = self.ln_in(x.flatten(2).transpose(1, 2))
        if self.use_posenc:
            pos = self._build_2d_pos(h, w, x.device, feats.dtype)
            feats = feats + pos.unsqueeze(0)
        q = self.query.to(dtype=feats.dtype).unsqueeze(0).expand(b, -1, -1)
        tokens, _ = self.attn(q, feats, feats, need_weights=False)
        return self.ln_out(tokens + self.mlp(tokens))


class TokenMoTELayer(nn.Module):
    """Token-level Mixture of Experts with noisy top-k routing and CV^2 load balancing."""

    def __init__(
        self,
        embedding_dim: int = 256,
        num_experts: int = 4,
        expert_rank: int = 64,
        top_k: int = 2,
    ) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_experts = num_experts
        self.top_k = min(top_k, num_experts)

        self.w_gate = nn.Linear(embedding_dim, num_experts, bias=False)
        self.w_noise = nn.Linear(embedding_dim, num_experts, bias=False)
        nn.init.zeros_(self.w_noise.weight)

        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(embedding_dim, expert_rank),
                nn.GELU(),
                nn.Linear(expert_rank, expert_rank),
            )
            for _ in range(num_experts)
        ])
        self.dte = nn.Linear(expert_rank, expert_rank)
        self.proj = nn.Linear(expert_rank, embedding_dim)
        self.norm = nn.LayerNorm(embedding_dim)

    @staticmethod
    def cv_squared(x: Tensor) -> Tensor:
        if x.numel() <= 1:
            return torch.zeros((), device=x.device, dtype=torch.float32)
        xf = x.float()
        return xf.var(unbiased=False) / (xf.mean().pow(2) + 1e-10)

    def forward(self, expert_tokens: Tensor, training: bool = True) -> tuple[Tensor, Tensor, Tensor]:
        """Route (B, T, D) expert tokens through MoTE.

        Returns:
            updated_tokens: (B, T, D)
            balance_loss: scalar CV^2 load-balancing loss
            sample_probs: (B, E) mean routing probabilities per sample
        """
        clean_logits = self.w_gate(expert_tokens)
        if training:
            noise_std = F.softplus(self.w_noise(expert_tokens)) + 1e-2
            logits = clean_logits + torch.randn_like(clean_logits) * noise_std
        else:
            logits = clean_logits

        probs = F.softmax(logits.float(), dim=-1)  # (B, T, E)
        topk_vals, topk_idx = torch.topk(probs, self.top_k, dim=-1)
        topk_norm = topk_vals / topk_vals.sum(dim=-1, keepdim=True).clamp(min=1e-8)

        sparse_gates = torch.zeros_like(probs).scatter(-1, topk_idx, topk_norm)
        # Compute all lightweight rank-64 experts in parallel and weight by sparse gates
        expert_outs = torch.stack([exp(expert_tokens) for exp in self.experts], dim=-2)  # (B, T, E, R)
        combined = (expert_outs * sparse_gates.to(expert_outs.dtype).unsqueeze(-1)).sum(dim=-2)  # (B, T, R)
        delta = self.proj(self.dte(combined))
        updated = self.norm(expert_tokens + delta)

        importance = probs.sum(dim=(0, 1))
        load = (sparse_gates > 0).float().sum(dim=(0, 1))
        balance_loss = self.cv_squared(importance) + self.cv_squared(load)
        sample_probs = probs.mean(dim=1)  # (B, E)
        return updated, balance_loss, sample_probs


class MedSAMSegMoTE(nn.Module):
    """Unified multi-modal MedSAM with SegMoTE (MoTE + PPT + Early ViT Fusion)."""

    def __init__(
        self,
        sam: nn.Module,
        *,
        num_experts: int = 4,
        ppt_tokens: int = 4,
        expert_rank: int = 64,
        top_k: int = 2,
        encoder_lora_depth: int = 4,
        encoder_lora_rank: int = 8,
        encoder_lora_alpha: int = 16,
        interm_block_idx: int = 2,
        use_ppt: bool = True,
        use_early_vit: bool = True,
        use_mote: bool = True,
        use_segmote_head: bool = True,
    ) -> None:
        super().__init__()
        self.sam = sam
        self.num_experts = num_experts
        self.ppt_tokens = ppt_tokens
        self.interm_block_idx = interm_block_idx
        self.use_ppt = use_ppt
        self.use_early_vit = use_early_vit
        self.use_mote = use_mote
        self.use_segmote_head = use_segmote_head

        transformer_dim = int(sam.mask_decoder.transformer_dim)
        vit_dim = int(sam.image_encoder.blocks[0].norm1.normalized_shape[0])
        self.transformer_dim = transformer_dim
        self.vit_dim = vit_dim

        # Freeze base MedSAM encoder & prompt encoder; optionally add lightweight Q/V LoRA
        self.sam.requires_grad_(False)
        self.sam.mask_decoder.requires_grad_(True)
        if encoder_lora_depth > 0:
            blocks = self.sam.image_encoder.blocks
            for block in blocks[-encoder_lora_depth:]:
                block.attn.qkv = LowRankQV(block.attn.qkv, encoder_lora_rank, encoder_lora_alpha)

        # Capture early global-attention ViT intermediate features via forward hook
        self._interm_feat: Tensor | None = None
        self._hook_handle = self.sam.image_encoder.blocks[interm_block_idx].register_forward_hook(
            self._capture_interm
        )

        # 1. PPT: Progressive Prompt Tokenization
        self.ppt = AttnPoolTokens(channels=transformer_dim, token_size=ppt_tokens, num_heads=8, use_posenc=True)

        # 2. MoTE: Expert tokens + per-layer token-level routing inside Mask Decoder
        self.expert_tokens = nn.Embedding(num_experts, transformer_dim)
        nn.init.normal_(self.expert_tokens.weight, std=0.02)
        num_decoder_layers = len(self.sam.mask_decoder.transformer.layers)
        self.mote_layers = nn.ModuleList([
            TokenMoTELayer(
                embedding_dim=transformer_dim,
                num_experts=num_experts,
                expert_rank=expert_rank,
                top_k=top_k,
            )
            for _ in range(num_decoder_layers)
        ])

        # 3. Early ViT + Image Embedding High-Res Feature Fusion (256x256x32)
        out_ch = transformer_dim // 8
        self.compress_vit_feat = nn.Sequential(
            nn.ConvTranspose2d(vit_dim, transformer_dim, kernel_size=2, stride=2),
            LayerNorm2d(transformer_dim),
            nn.GELU(),
            nn.ConvTranspose2d(transformer_dim, out_ch, kernel_size=2, stride=2),
        )
        self.expert_embedding_encoder = nn.Sequential(
            nn.ConvTranspose2d(transformer_dim, transformer_dim // 4, kernel_size=2, stride=2),
            LayerNorm2d(transformer_dim // 4),
            nn.GELU(),
            nn.ConvTranspose2d(transformer_dim // 4, out_ch, kernel_size=2, stride=2),
        )
        self.expert_feature_fusion = nn.Sequential(
            nn.Conv2d(out_ch, transformer_dim // 4, kernel_size=3, stride=1, padding=1),
            LayerNorm2d(transformer_dim // 4),
            nn.GELU(),
            nn.Conv2d(transformer_dim // 4, out_ch, kernel_size=3, stride=1, padding=1),
        )

        # 4. Expert mask hypernetworks + residual base mask fusion
        self.expert_output_mlps = nn.ModuleList([
            DecoderMLP(transformer_dim, transformer_dim, out_ch, num_layers=3)
            for _ in range(num_experts)
        ])

        # Freeze inactive ablation modules so parameter_counts() reflects true active trainable params
        if not self.use_ppt:
            self.ppt.requires_grad_(False)
        if not self.use_early_vit:
            self.compress_vit_feat.requires_grad_(False)
        if not self.use_mote:
            self.mote_layers.requires_grad_(False)
        if not self.use_segmote_head:
            self.expert_tokens.requires_grad_(False)
            self.mote_layers.requires_grad_(False)
            self.compress_vit_feat.requires_grad_(False)
            self.expert_embedding_encoder.requires_grad_(False)
            self.expert_feature_fusion.requires_grad_(False)
            self.expert_output_mlps.requires_grad_(False)

    def _capture_interm(self, _module: nn.Module, _inp: tuple[Tensor, ...], out: Tensor) -> None:
        self._interm_feat = out

    def preprocess_1024(self, images_u8_or_f32: Tensor) -> Tensor:
        """Resize (B, 3, H, W) to 1024x1024 and per-image min-max normalize to [0, 1]."""
        x = images_u8_or_f32.float()
        x_1024 = F.interpolate(x, size=(1024, 1024), mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 255.0)
        low = x_1024.amin(dim=(1, 2, 3), keepdim=True)
        high = x_1024.amax(dim=(1, 2, 3), keepdim=True)
        return (x_1024 - low) / (high - low).clamp(min=1e-8)

    def forward(
        self,
        images_u8_or_f32: Tensor,
        *,
        out_size: tuple[int, int] | None = None,
    ) -> dict[str, Tensor]:
        """Prompt-free forward pass returning upsampled logits, balance loss, and routing probs."""
        b, _, orig_h, orig_w = images_u8_or_f32.shape
        target_size = out_size if out_size is not None else (orig_h, orig_w)

        x_norm = self.preprocess_1024(images_u8_or_f32)
        self._interm_feat = None
        image_embeddings = self.sam.image_encoder(x_norm)
        interm = self._interm_feat
        if interm is None:
            raise RuntimeError("Failed to capture intermediate ViT features")

        # PPT: generate feature-conditioned sparse prompt tokens (or omit when use_ppt=False)
        _, dense_prompt = self.sam.prompt_encoder(points=None, boxes=None, masks=None)
        dense_prompt = dense_prompt.expand(b, -1, -1, -1)

        md = self.sam.mask_decoder
        n_base = 1 + md.num_mask_tokens  # iou_token + 4 mask_tokens = 5
        base_tokens = torch.cat([md.iou_token.weight, md.mask_tokens.weight], dim=0)

        # Prepare spatial image embeddings & positional encodings
        src = image_embeddings + dense_prompt
        pos_src = self.sam.prompt_encoder.get_dense_pe().expand(b, -1, -1, -1)
        bsz, c, h, w = src.shape

        # Pure MedSAM Mask Decoder path (without SegMoTE expert tokens/head; optional PPT)
        if not self.use_segmote_head:
            tokens = base_tokens.unsqueeze(0).expand(b, -1, -1)
            if self.use_ppt:
                ppt_sparse = self.ppt(image_embeddings)  # (B, P, 256)
                tokens = torch.cat([tokens, ppt_sparse], dim=1)
            hs, src_out = md.transformer(src, pos_src, tokens)
            src_2d = src_out.transpose(1, 2).view(bsz, c, h, w)
            upscaled = md.output_upscaling(src_2d)  # (B, 32, 256, 256)
            mask_token_0 = hs[:, 1, :]
            base_hyper = md.output_hypernetworks_mlps[0](mask_token_0).unsqueeze(1)
            ub, uc, uh, uw = upscaled.shape
            low_res_logits = (base_hyper @ upscaled.view(ub, uc, uh * uw)).view(ub, 1, uh, uw)
            logits = F.interpolate(low_res_logits.float(), size=target_size, mode="bilinear", align_corners=False)
            uniform_probs = torch.full(
                (bsz, self.num_experts),
                1.0 / self.num_experts,
                device=images_u8_or_f32.device,
                dtype=torch.float32,
            )
            return {
                "logits": logits,
                "low_res_logits": low_res_logits,
                "balance_loss": torch.zeros((), device=images_u8_or_f32.device, dtype=torch.float32),
                "router_probs": uniform_probs,
                "moe_idx": uniform_probs.argmax(dim=-1),
            }

        exp_tokens = self.expert_tokens.weight
        output_tokens = torch.cat([base_tokens, exp_tokens], dim=0).unsqueeze(0).expand(b, -1, -1)
        if self.use_ppt:
            ppt_sparse = self.ppt(image_embeddings)  # (B, P, 256)
            tokens = torch.cat([output_tokens, ppt_sparse], dim=1)  # (B, n_base + E + P, 256)
        else:
            tokens = output_tokens  # (B, n_base + E, 256)

        # Run SAM TwoWayTransformer with MoTE routing injected on expert tokens
        transformer = md.transformer
        keys = src.flatten(2).permute(0, 2, 1)
        key_pe = pos_src.flatten(2).permute(0, 2, 1)
        queries = tokens
        query_pe = tokens

        total_balance_loss = torch.zeros((), device=images_u8_or_f32.device, dtype=torch.float32)
        last_router_probs = None

        for layer, mote in zip(transformer.layers, self.mote_layers):
            if layer.skip_first_layer_pe:
                queries = layer.self_attn(q=queries, k=queries, v=queries)
            else:
                q = queries + query_pe
                queries = queries + layer.self_attn(q=q, k=q, v=queries)
            queries = layer.norm1(queries)

            q = queries + query_pe
            k = keys + key_pe
            queries = queries + layer.cross_attn_token_to_image(q=q, k=k, v=keys)
            queries = layer.norm2(queries)

            # Split standard SAM tokens vs MoTE expert tokens
            q_front = queries[:, :n_base, :]
            q_exp = queries[:, n_base : n_base + self.num_experts, :]
            q_ppt = queries[:, n_base + self.num_experts :, :]

            q_sam = torch.cat([q_front, q_ppt], dim=1)
            q_sam = layer.norm3(q_sam + layer.mlp(q_sam))

            if self.use_mote:
                q_exp_out, bal_loss, router_probs = mote(q_exp, training=self.training)
                total_balance_loss = total_balance_loss + bal_loss
                last_router_probs = router_probs
            else:
                q_exp_out = layer.norm3(q_exp + layer.mlp(q_exp))
                last_router_probs = torch.full(
                    (bsz, self.num_experts),
                    1.0 / self.num_experts,
                    device=images_u8_or_f32.device,
                    dtype=torch.float32,
                )

            queries = torch.cat([q_sam[:, :n_base, :], q_exp_out, q_sam[:, n_base:, :]], dim=1)

            q = queries + query_pe
            k = keys + key_pe
            keys = layer.norm4(keys + layer.cross_attn_image_to_token(q=k, k=q, v=queries))

        q = queries + query_pe
        k = keys + key_pe
        queries = transformer.norm_final_attn(queries + transformer.final_attn_token_to_image(q=q, k=k, v=keys))

        # Decode upscaled mask features + early ViT high-res features
        src_2d = keys.transpose(1, 2).view(bsz, c, h, w)
        upscaled = md.output_upscaling(src_2d)  # (B, 32, 256, 256)

        vit_feat_2d = interm.permute(0, 3, 1, 2).contiguous()  # (B, 768, 64, 64)
        expert_feat = (
            self.expert_feature_fusion(upscaled)
            + self.expert_embedding_encoder(image_embeddings)
        )
        if self.use_early_vit:
            expert_feat = expert_feat + self.compress_vit_feat(vit_feat_2d)

        # Base mask token (index 1 = single-mask token) + Expert hypernetworks
        mask_token_0 = queries[:, 1, :]
        base_hyper = md.output_hypernetworks_mlps[0](mask_token_0).unsqueeze(1)  # (B, 1, 32)
        ub, uc, uh, uw = upscaled.shape
        base_logit = (base_hyper @ upscaled.view(ub, uc, uh * uw)).view(ub, 1, uh, uw)

        exp_out_tokens = queries[:, n_base : n_base + self.num_experts, :]
        exp_hyper = torch.stack(
            [self.expert_output_mlps[i](exp_out_tokens[:, i, :]) for i in range(self.num_experts)],
            dim=1,
        )  # (B, E, 32)
        expert_logits = (exp_hyper @ expert_feat.view(ub, uc, uh * uw)).view(ub, self.num_experts, uh, uw)

        # Combine expert masks using sample-level MoTE routing probabilities + base residual
        assert last_router_probs is not None
        routed_logit = (expert_logits * last_router_probs.to(expert_logits.dtype)[:, :, None, None]).sum(dim=1, keepdim=True)
        low_res_logits = routed_logit + 0.25 * base_logit

        logits = F.interpolate(low_res_logits.float(), size=target_size, mode="bilinear", align_corners=False)
        moe_idx = last_router_probs.argmax(dim=-1)

        return {
            "logits": logits,
            "low_res_logits": low_res_logits,
            "balance_loss": total_balance_loss / max(1, len(self.mote_layers)),
            "router_probs": last_router_probs,
            "moe_idx": moe_idx,
        }

    def trainable_state_dict(self) -> dict[str, Tensor]:
        trainable_names = {n for n, p in self.named_parameters() if p.requires_grad}
        return {k: v.detach().cpu().clone() for k, v in self.state_dict().items() if k in trainable_names}

    def load_trainable_state_dict(self, state: dict[str, Tensor]) -> None:
        incompatible = self.load_state_dict(state, strict=False)
        if incompatible.unexpected_keys:
            raise ValueError(f"Unexpected keys in SegMoTE checkpoint: {incompatible.unexpected_keys[:5]}")

    def parameter_counts(self) -> dict[str, int]:
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        frozen = sum(p.numel() for p in self.parameters() if not p.requires_grad)
        segmote_new = sum(
            p.numel()
            for n, p in self.named_parameters()
            if p.requires_grad and not n.startswith("sam.")
        )
        return {
            "trainable_total": trainable,
            "frozen_total": frozen,
            "segmote_added": segmote_new,
            "total": trainable + frozen,
        }
