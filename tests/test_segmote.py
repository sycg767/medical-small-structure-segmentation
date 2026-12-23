"""Unit tests for MedSAM-SegMoTE (MoTE + PPT + Early ViT Fusion)."""

import importlib.util
import unittest

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_SAM = importlib.util.find_spec("segment_anything") is not None
if HAS_TORCH:
    import torch

    from models.medsam.segmote import AttnPoolTokens, MedSAMSegMoTE, TokenMoTELayer


@unittest.skipUnless(HAS_TORCH, "requires optional PyTorch")
class TestSegMoTE(unittest.TestCase):
    def test_ppt_and_mote_shapes_and_gradients(self) -> None:
        ppt = AttnPoolTokens(channels=256, token_size=4, num_heads=8, use_posenc=True)
        feat = torch.randn(2, 256, 16, 16)
        tokens = ppt(feat)
        self.assertEqual(tuple(tokens.shape), (2, 4, 256))

        mote = TokenMoTELayer(embedding_dim=256, num_experts=4, expert_rank=64, top_k=2)
        out, bal_loss, probs = mote(tokens, training=True)
        self.assertEqual(tuple(out.shape), (2, 4, 256))
        self.assertEqual(tuple(probs.shape), (2, 4))
        self.assertTrue(torch.allclose(probs.sum(dim=-1), torch.ones(2), atol=1e-5))
        (out.pow(2).mean() + 0.1 * bal_loss).backward()
        self.assertIsNotNone(mote.w_gate.weight.grad)

    @unittest.skipUnless(HAS_SAM, "requires optional segment_anything")
    def test_medsam_segmote_forward_and_save_reload(self) -> None:
        from segment_anything import sam_model_registry

        sam = sam_model_registry["vit_b"]()
        model = MedSAMSegMoTE(
            sam,
            num_experts=4,
            ppt_tokens=4,
            expert_rank=64,
            top_k=2,
            encoder_lora_depth=4,
            encoder_lora_rank=8,
            encoder_lora_alpha=16,
        )
        counts = model.parameter_counts()
        self.assertGreater(counts["trainable_total"], 4_000_000)
        self.assertGreater(counts["frozen_total"], 85_000_000)

        x = torch.randint(0, 256, (1, 3, 128, 128), dtype=torch.uint8)
        model.eval()
        with torch.no_grad():
            out1 = model(x, out_size=(128, 128))
        self.assertEqual(tuple(out1["logits"].shape), (1, 1, 128, 128))
        self.assertEqual(tuple(out1["router_probs"].shape), (1, 4))

        # Verify trainable_state_dict reload reproduces identical logits
        sd = model.trainable_state_dict()
        with torch.no_grad():
            for p in model.parameters():
                if p.requires_grad:
                    p.zero_()
        model.load_trainable_state_dict(sd)
        with torch.no_grad():
            out2 = model(x, out_size=(128, 128))
        self.assertLess(float((out1["logits"] - out2["logits"]).abs().max()), 1e-6)


if __name__ == "__main__":
    unittest.main()
