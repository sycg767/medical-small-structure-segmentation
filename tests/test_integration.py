import unittest

import numpy as np

from scripts.check_upload import allowed_path, content_problems
from web.app import infer, png_uri


class PublicIntegrationTests(unittest.TestCase):
    def test_synthetic_web_and_metrics_without_hardware(self):
        image = np.zeros((12, 16, 3), dtype=np.uint8)
        image[:, :, 1] = 173
        gt = np.zeros((12, 16), dtype=np.uint8)
        gt[3:9, 4:12] = 255
        result = infer({"task": "chase_db1", "model": "mock", "image": png_uri(image).split(",", 1)[1],
                        "gt": png_uri(gt).split(",", 1)[1]}, "cpu", allow_mock=True)
        self.assertEqual(result["metrics"]["dice"], 1)
        self.assertEqual(result["metrics"]["hd95"], 0)
        self.assertTrue(result["mock"])
        self.assertTrue(result["mask_png"].startswith("data:image/png;base64,"))

    def test_upload_guard_does_not_accept_data_or_binary(self):
        self.assertTrue(allowed_path("datasets/releases/ultrasound/splits.csv"))
        self.assertFalse(allowed_path("datasets/ultrasound/masks/12_2.png"))
        self.assertFalse(allowed_path("results/member_b/per_sample.csv"))
        self.assertFalse(allowed_path("configs/.env"))
        self.assertIn("binary content", content_problems(b"text\0hidden"))
        synthetic_token = ("gh" + "p_" + "A" * 30).encode()
        self.assertIn("credential pattern", content_problems(synthetic_token))
