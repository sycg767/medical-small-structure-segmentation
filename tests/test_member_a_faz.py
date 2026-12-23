"""FAZ recipe preservation, layer semantics and input contract."""

import importlib.util
import unittest

import numpy as np

from models.member_a_faz import FazPredictor, candidate_grids, make_config
from shared.contracts import validate_mask
from tools.run_a_faz import Faz


class FazRecipeTests(unittest.TestCase):
    def test_threshold_recipes_match_delivery_on_repeated_gray(self):
        y, x = np.indices((304, 304))
        gray = np.clip(20 + np.hypot(x - 152, y - 152), 0, 255).astype(np.uint8)
        image = np.repeat(gray[:, :, None], 3, axis=2)
        for method, grid in candidate_grids().items():
            if method == "v3":
                continue
            for settings in grid:
                with self.subTest(method=method, settings=settings):
                    actual = FazPredictor(make_config(method, settings)).predict(image)
                    np.testing.assert_array_equal(actual, Faz(settings).predict(image))

    def test_uses_only_ilm_opl_and_restores_original_space(self):
        image = np.random.default_rng(13).integers(0, 256, (83, 97, 3), dtype=np.uint8)
        original = image.copy()
        altered = image.copy()
        altered[:, :, 0] = 0
        altered[:, :, 2] = 255
        for method, grid in candidate_grids().items():
            if method == "v3" and importlib.util.find_spec("cv2") is None:
                continue
            with self.subTest(method=method):
                model = FazPredictor(make_config(method, grid[0]))
                mask = model.predict(image)
                validate_mask(mask, (83, 97))
                np.testing.assert_array_equal(mask, model.predict(altered))
                np.testing.assert_array_equal(image, original)
                with self.assertRaises(ValueError):
                    model.predict(image, prompt=object())

    def test_rejects_wrong_layer_and_grid(self):
        settings = candidate_grids()["otsu"][0]
        for change in (dict(input_channel_index=0), dict(input_channel="RGB"),
                       dict(settings={"method": "otsu", "enhanced": True})):
            with self.assertRaises(ValueError):
                FazPredictor(dict(make_config("otsu", settings), **change))
