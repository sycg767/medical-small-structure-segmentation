"""Unit tests for Ultrasound Opt V2 losses, stratified 60:40 sampler, dual threshold, and selection rule."""

import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np

HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch

    ROOT = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(ROOT / "server_tools" / "octa"))

    from us_v2_common import (
        build_stratified_epoch_indices,
        compute_us_v2_loss,
        image_presence_score,
        prob_to_mask,
        select_best_candidate,
        soft_tversky_loss,
    )


@unittest.skipUnless(HAS_TORCH, "requires optional PyTorch")
class TestUltrasoundOptV2(unittest.TestCase):
    def test_tversky_loss_asymmetry_and_gradients(self):
        target = torch.zeros((1, 1, 16, 16), dtype=torch.float32)
        target[:, :, 4:12, 4:12] = 1.0  # 64 positive pixels
        # Pure FN vs pure FP of equal pixel count: beta=0.7 must penalize FN more than alpha=0.3 penalizes FP
        pred_fn = target.clone()
        pred_fn[:, :, 4:6, 4:12] = 0.0  # 16 FN
        pred_fp = target.clone()
        pred_fp[:, :, 0:2, 4:12] = 1.0  # 16 FP
        loss_fn = soft_tversky_loss(pred_fn, target, alpha=0.3, beta=0.7, smooth=1.0)
        loss_fp = soft_tversky_loss(pred_fp, target, alpha=0.3, beta=0.7, smooth=1.0)
        self.assertGreater(float(loss_fn), float(loss_fp))

        logits = torch.randn((1, 1, 16, 16), requires_grad=True)
        probs = torch.sigmoid(logits)
        loss = compute_us_v2_loss("tversky", logits, probs, target, is_positive=True)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(float(logits.grad.abs().sum()), 0.0)

    def test_empty_mask_loss_and_negative_reweighting(self):
        logits = torch.zeros((1, 1, 16, 16), requires_grad=True)
        probs = torch.sigmoid(logits)
        empty = torch.zeros((1, 1, 16, 16), dtype=torch.float32)
        l_bal = compute_us_v2_loss("balanced", logits, probs, empty, is_positive=False)
        l_neg = compute_us_v2_loss("neg_weight", logits, probs, empty, is_positive=False)
        l_comb = compute_us_v2_loss("combined", logits, probs, empty, is_positive=False)
        self.assertAlmostEqual(float(l_neg), 0.25 * float(l_bal), places=5)
        self.assertAlmostEqual(float(l_comb), 0.50 * float(l_bal), places=5)
        l_neg.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_stratified_60_40_sampler_ratio_and_full_coverage(self):
        rows = []
        for p in range(10):
            for i in range(40):
                rows.append({"sample_id": f"{p}_{i}", "patient_id": str(p), "has_foreground": "1" if i < 15 else "0"})
        seen = set()
        for ep in range(1, 13):
            idxs, st = build_stratified_epoch_indices(rows, epoch=ep, seed=42, pos_ratio=0.60)
            self.assertEqual(len(idxs), len(rows))
            self.assertAlmostEqual(st["actual_pos_ratio"], 0.60, places=2)
            seen.update(idxs)
        self.assertEqual(len(seen), len(rows))

    def test_dual_threshold_and_selection_constraint(self):
        prob = np.full((20, 20), 0.05, dtype=np.float32)
        prob[0, 0:2] = 0.60  # top 0.5% = 2 pixels -> mean 0.60
        self.assertAlmostEqual(image_presence_score(prob, 0.005), 0.60, places=5)
        m_pass = prob_to_mask(prob, t_seg=0.25, t_presence=0.55)
        m_block = prob_to_mask(prob, t_seg=0.25, t_presence=0.65)
        self.assertEqual(int(m_pass.sum()), 2)
        self.assertEqual(int(m_block.sum()), 0)

        cands = [
            {"exp_id": "A", "epoch": 4, "scheme": "single", "t_seg": 0.50, "all_dice": 0.720, "pos_dice": 0.800, "pos_empty_rate": 0.1, "neg_fp_rate": 0.1},
            {"exp_id": "B", "epoch": 6, "scheme": "single", "t_seg": 0.40, "all_dice": 0.740, "pos_dice": 0.650, "pos_empty_rate": 0.1, "neg_fp_rate": 0.1},
        ]
        sel = select_best_candidate(cands, d_all_ref=0.7514, max_drop=0.015)
        self.assertTrue(sel["satisfies_constraint"])
        self.assertEqual(sel["selected"]["exp_id"], "B")  # A violates 0.7514 - 0.015 = 0.7364


if __name__ == "__main__":
    unittest.main()
