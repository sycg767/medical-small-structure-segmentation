"""CPU-only checks. The public CI image does not install the optional training stack."""

import importlib.util
import unittest

HAS_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAS_TORCH, "requires optional PyTorch")
class LoRATests(unittest.TestCase):
    def test_qv_merge_preserves_keys_and_eval_predictions(self):
        import torch
        from models.medsam.lora import LowRankQV

        torch.manual_seed(41)
        layer = torch.nn.Linear(12, 36)
        x = torch.randn(2, 4, 4, 12)
        original = layer(x).detach()
        adapter = LowRankQV(layer, rank=3, alpha=8)
        torch.testing.assert_close(adapter(x), original, rtol=0, atol=0)
        opt = torch.optim.SGD(adapter.parameters(), lr=.02)
        for _ in range(2):
            opt.zero_grad()
            adapter(x).square().mean().backward()
            opt.step()
        expected = adapter(x).detach()
        self.assertIsNone(layer.weight.grad)
        self.assertGreater(adapter.down.weight.grad.abs().sum().item(), 0)
        self.assertFalse(torch.equal(expected[..., :12], original[..., :12]))
        self.assertFalse(torch.equal(expected[..., 24:], original[..., 24:]))
        torch.testing.assert_close(expected[..., 12:24], original[..., 12:24], rtol=0, atol=0)
        torch.testing.assert_close(adapter.merge()(x), expected, rtol=1e-5, atol=2e-6)

    def test_only_last_two_qv_and_decoder_are_trainable(self):
        from torch import nn
        from models.medsam.lora import enable_joint, merge_joint

        sam = nn.Module()
        sam.prompt_encoder = nn.Linear(3, 3)
        sam.image_encoder = nn.Module()
        sam.image_encoder.blocks = nn.ModuleList(nn.Module() for _ in range(4))
        for block in sam.image_encoder.blocks:
            block.attn = nn.Module()
            block.attn.qkv = nn.Linear(12, 36)
        sam.mask_decoder = nn.Linear(3, 3)
        keys = set(sam.state_dict())
        params = enable_joint(sam, rank=2)
        self.assertEqual(sum(p.numel() for p in params), 2 * 4 * 2 * 12)
        self.assertEqual({k for k, p in sam.named_parameters() if p.requires_grad},
                         {"mask_decoder.bias", "mask_decoder.weight"} |
                         {f"image_encoder.blocks.{i}.attn.qkv.{k}.weight"
                          for i in (2, 3) for k in ("down", "q", "v")})
        self.assertEqual(set(merge_joint(sam).state_dict()), keys)

    @unittest.skipUnless(importlib.util.find_spec("segment_anything") and importlib.util.find_spec("skimage"),
                         "requires MedSAM training stack")
    def test_validation_uses_case_macro_and_both_empty(self):
        from tools.finetune_medsam_lora import validation_score

        counts = [("a", 0, 0, 0), ("a", 0, 0, 1), ("b", 1, 1, 1)]
        self.assertEqual(validation_score(counts), {"positive": .5, "all": .75})
