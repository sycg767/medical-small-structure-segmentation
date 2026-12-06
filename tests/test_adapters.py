import unittest

import numpy as np

from models.medsam.adapter import MedSAMPredictor, read_config
from shared.contracts import Prompt, TASK_IDS, validate_mask
from shared.registry import settings


class AdapterTests(unittest.TestCase):
    def test_med_sam_configs_for_each_task(self):
        for task in TASK_IDS:
            with self.subTest(task=task):
                self.assertEqual(read_config(task)["task_id"], task)

    def test_zero_proposals_works_without_weights(self):
        image = np.zeros((5, 7, 3), dtype=np.uint8)
        model = MedSAMPredictor(model=None, device="cpu", threshold=0.5)
        output = model.predict(image, prompt=Prompt((), "auto"))
        validate_mask(output, image.shape[:2])
        self.assertFalse(output.any())

    def test_wrong_coordinates_and_unknown_registry_id(self):
        image = np.zeros((5, 7, 3), dtype=np.uint8)
        model = MedSAMPredictor(model=None, device="cpu", threshold=0.5)
        with self.assertRaises(ValueError):
            model.predict(image, prompt=Prompt(((0, 0, 8, 5),), "manual"))
        with self.assertRaises(ValueError):
            settings("../../other", "chase_db1")
