"""Optional CPU tests for the member C round-two extensions."""

import importlib.util
import unittest

import numpy as np

TRAINING = all(importlib.util.find_spec(name) for name in ("torch", "skimage", "segment_anything"))


@unittest.skipUnless(TRAINING, "requires optional MedSAM dependencies")
class RoundTwoTests(unittest.TestCase):
    def test_crop_projection_and_augmentation(self):
        import torch
        from models.medsam.multiscale import crop_geometry, project_context
        from tools.run_medsam_round2 import augment

        box = (0, 2, 10, 12)
        rect, local = crop_geometry((16, 20), box, .2)
        self.assertEqual(rect, (0, 0, 12, 14))
        self.assertEqual(local, box)
        f = torch.arange(16.).reshape(1, 1, 4, 4)
        torch.testing.assert_close(project_context(f, (16, 20), (0, 0, 20, 16)), f)
        img = np.zeros((16, 20, 3), np.uint8)
        mask = np.zeros(img.shape[:2], np.uint8)
        mask[2:12, 0:10] = 1
        _, mirrored, boxes = augment(img, mask, (box,), 4, True)
        self.assertEqual(boxes, ((10, 4, 20, 14),))
        self.assertEqual(int(mirrored[4:14, 10:20].sum()), 100)

    def test_empty_prompt_and_weighted_negative(self):
        import torch
        from models.medsam.multiscale import probabilities
        from shared.contracts import Prompt
        from tools.run_medsam_round2 import loss_fn

        im = np.zeros((13, 25, 3), np.uint8)
        p, tile = probabilities(None, im, Prompt((), "auto"), {"tiles":True})
        self.assertFalse(p.any())
        self.assertIsNone(tile)
        target = torch.zeros((1, 1, 5, 6))
        logits = torch.zeros_like(target, requires_grad=True)
        loss = loss_fn(logits, target, dict(negative_weight=.2))
        self.assertAlmostEqual(loss.item(), np.log(2)*.2, places=6)
        target[0, 0, 2, 1] = 1.
        loss = loss_fn(logits, target, dict(overlap="focal_tversky", fp_weight=.55,
                                            fn_weight=.45, focal_power=4/3))
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertLess(float(logits.grad[0, 0, 2, 1]), 0)

    def test_ultrasound_validation_penalizes_fp_and_empty(self):
        from tools.run_medsam_round2 import score_counts

        correct = [("a", 1, 1, 1), ("a", 0, 0, 0), ("b", 0, 0, 0)]
        result = score_counts(correct, "ultrasound")
        self.assertAlmostEqual(result["score"], 1.)
        wrong = score_counts([("a", 0, 0, 1), ("a", 0, 1, 0), ("b", 0, 0, 0)], "ultrasound")
        self.assertEqual(wrong["negative_specificity"], .5)
        self.assertEqual(wrong["negative_fp"], 1)
        self.assertEqual(wrong["positive_empty"], 1)
        self.assertLess(wrong["score"], result["score"])
