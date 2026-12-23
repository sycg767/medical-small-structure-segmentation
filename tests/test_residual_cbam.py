"""Unit tests for ResidualCBAM parameter count, zero-init identity, 2-step gradient flow, and merge safety."""

import importlib.util
import unittest

HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch
    from torch import nn

    from models.medsam.lora import LowRankQV
    from models.medsam.residual_cbam import ResidualCBAM, merge_joint_preserving_cbam


@unittest.skipUnless(HAS_TORCH, "requires optional PyTorch")
class TestResidualCBAM(unittest.TestCase):
    def test_exact_parameter_counts(self):
        cbam = ResidualCBAM(channels=256, reduction=16, spatial_kernel=7)
        ca_p = sum(p.numel() for p in cbam.channel_attention.parameters())
        sa_p = sum(p.numel() for p in cbam.spatial_attention.parameters())
        g_p = cbam.gamma.numel()
        self.assertEqual(ca_p, 8192)
        self.assertEqual(sa_p, 98)
        self.assertEqual(g_p, 1)
        self.assertEqual(sum(p.numel() for p in cbam.parameters()), 8291)

    def test_zero_init_identity_and_two_step_gradient_flow(self):
        torch.manual_seed(42)
        cbam = ResidualCBAM(channels=256, reduction=16, spatial_kernel=7)
        x = torch.randn(1, 256, 64, 64)
        out, attn = cbam(x, return_attn=True)
        self.assertEqual(tuple(out.shape), (1, 256, 64, 64))
        self.assertEqual(float((out - x).abs().max()), 0.0)
        self.assertEqual(tuple(attn["mc"].shape), (1, 256, 1, 1))
        self.assertEqual(tuple(attn["ms"].shape), (1, 1, 64, 64))

        opt = torch.optim.AdamW(cbam.parameters(), lr=1e-2)
        # Step 1: gamma=0 -> gamma gets non-zero grad; CA/SA grads are 0 mathematically
        loss1 = (out ** 2).mean()
        opt.zero_grad()
        loss1.backward()
        self.assertIsNotNone(cbam.gamma.grad)
        self.assertGreater(float(cbam.gamma.grad.abs().item()), 0.0)
        opt.step()
        self.assertNotEqual(float(cbam.gamma.item()), 0.0)

        # Step 2: gamma != 0 -> both CA and SA must receive finite non-zero gradients
        out2 = cbam(x)
        loss2 = (out2 ** 2).mean()
        opt.zero_grad()
        loss2.backward()
        ca_grad = sum(float(p.grad.abs().sum().item()) for p in cbam.channel_attention.parameters() if p.grad is not None)
        sa_grad = sum(float(p.grad.abs().sum().item()) for p in cbam.spatial_attention.parameters() if p.grad is not None)
        self.assertGreater(ca_grad, 0.0)
        self.assertGreater(sa_grad, 0.0)

    def test_merge_preserves_residual_cbam(self):
        class DummyBlock(nn.Module):
            def __init__(self):
                super().__init__()
                self.attn = nn.Module()
                self.attn.qkv = LowRankQV(nn.Linear(16, 48), rank=4, alpha=8)

        class DummySAM(nn.Module):
            def __init__(self):
                super().__init__()
                self.image_encoder = nn.Module()
                self.image_encoder.blocks = nn.ModuleList([DummyBlock()])
                self.residual_cbam = ResidualCBAM(256, 16, 7)

        sam = DummySAM()
        merge_joint_preserving_cbam(sam)
        self.assertIsInstance(sam.image_encoder.blocks[0].attn.qkv, nn.Linear)
        self.assertTrue(hasattr(sam, "residual_cbam"))
        self.assertEqual(sum(p.numel() for p in sam.residual_cbam.parameters()), 8291)


if __name__ == "__main__":
    unittest.main()
