"""Traditional model contract and real (non-mock) Web integration regressions."""

import importlib
import importlib.util
import unittest
from unittest.mock import patch

import numpy as np

from shared.contracts import TASK_IDS, validate_mask
from shared.paths import ROOT
from web.app import decode, infer, png_uri


HAS_CV = importlib.util.find_spec("cv2") is not None
HAS_API = all(importlib.util.find_spec(m) is not None for m in ("fastapi", "httpx"))


class MemberAAdapterTests(unittest.TestCase):
    def test_baseline_contract_and_cpu_routing_on_cuda_server(self):
        image = np.random.default_rng(7).integers(0, 256, (48, 63, 3), dtype=np.uint8)
        original = image.copy()
        for model in ("otsu", "adaptive_threshold"):
            adapter = importlib.import_module(f"models.{model}.adapter")
            for task in TASK_IDS:
                with self.subTest(model=model, task=task):
                    cfg = ROOT / f"configs/{model}_{task}.json"
                    predictor = adapter.load_model(task_id=task, device="cpu", config_path=cfg)
                    mask = predictor.predict(image)
                    validate_mask(mask, image.shape[:2])
                    np.testing.assert_array_equal(image, original)
                    result = infer(dict(task=task, model=model, image=png_uri(image).split(",")[1]),
                                   "cuda:999", False)
                    np.testing.assert_array_equal(decode(result["mask_png"].split(",")[1], is_mask=True), mask)
                    self.assertEqual(result["device"], "cpu")
                    self.assertIsNone(result["metrics"])
                    self.assertFalse(result["mock"])

    def test_invalid_device_and_cross_task_config_are_rejected(self):
        for model in ("otsu", "adaptive_threshold"):
            adapter = importlib.import_module(f"models.{model}.adapter")
            cfg = ROOT / f"configs/{model}_chase_db1.json"
            with self.assertRaises(ValueError):
                adapter.load_model(task_id="ultrasound", device="cpu", config_path=cfg)
            for device in ("cuda:999", "invalid", ""):
                with self.assertRaises(ValueError):
                    adapter.load_model(task_id="chase_db1", device=device, config_path=cfg)

    @unittest.skipUnless(HAS_CV, "Install requirements/traditional.txt for V3")
    def test_v3_original_size_and_empty_fov(self):
        from models.member_a_v3 import load_model, prepare, segment

        for task in TASK_IDS:
            predictor = load_model(task_id=task, device="cpu", config_path=ROOT / f"configs/member_a_v3_{task}.json")
            for shape in ((37, 51), (1, 1)):
                image = np.zeros((*shape, 3), dtype=np.uint8)
                mask = predictor.predict(image)
                validate_mask(mask, shape)
                if task == "chase_db1":
                    self.assertFalse(mask.any())
        predictor = load_model(task_id="ultrasound", device="cpu", config_path=ROOT / "configs/member_a_v3_ultrasound.json")
        image = np.random.default_rng(9).integers(0, 256, (420, 580, 3), dtype=np.uint8)
        original = image.copy()
        expected = segment("ultrasound", prepare("ultrasound", image), predictor.settings)
        np.testing.assert_array_equal(predictor.predict(image), expected)
        np.testing.assert_array_equal(image, original)


@unittest.skipUnless(HAS_API and HAS_CV, "FastAPI/httpx/OpenCV are needed for Web integration")
class MemberAWebTests(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient
        from web.backend.main import app
        from web.backend.settings import settings

        self.device = patch.object(settings, "device", "cuda:999")
        self.mock = patch.object(settings, "allow_mock", False)
        self.device.start()
        self.mock.start()
        self.addCleanup(self.device.stop)
        self.addCleanup(self.mock.stop)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)
        image = np.random.default_rng(1).integers(0, 256, (64, 83, 3), dtype=np.uint8)
        self.image = png_uri(image).split(",")[1]
        self.gt = png_uri(np.zeros((64, 83), dtype=np.uint8)).split(",")[1]

    def test_catalog_segment_compare_and_export(self):
        ids = ("otsu", "adaptive_threshold", "otsu_v2", "adaptive_threshold_v2", "member_a_v3")
        catalog = {m["id"]: m for m in self.client.get("/api/models").json()["models"]}
        for task in TASK_IDS:
            methods = (*ids, "member_a_v3_gate") if task == "ultrasound" else ids
            for model in methods:
                with self.subTest(task=task, model=model):
                    self.assertTrue(catalog[model]["tasks"][task]["available"])
                    response = self.client.post("/api/segment", json=dict(task=task, model=model, image=self.image, gt=self.gt))
                    self.assertEqual(response.status_code, 200, response.text)
                    result = response.json()
                    self.assertEqual(result["device"], "cpu")
                    self.assertEqual(result["prompt_source"], "none")
                    self.assertEqual(result["model_id"], model)
                    validate_mask(decode(result["mask_png"].split(",")[1], is_mask=True), (64, 83))
                    exported = self.client.get("/api/export/" + result["run_id"])
                    self.assertEqual(exported.status_code, 200)
                    self.assertEqual(exported.json()["config_sha256"], result["config_sha256"])
                    self.assertEqual(len(result["config_sha256"]), 64)
            compared = self.client.post("/api/compare", json=dict(task=task, models=list(methods), image=self.image, gt=self.gt))
            self.assertEqual(compared.status_code, 200, compared.text)
            self.assertEqual(len(compared.json()["results"]), len(methods))
            for result in compared.json()["results"]:
                self.assertNotIn("error", result)
        self.assertTrue(catalog["member_a_v3"]["tasks"]["octa500_faz"]["available"])
        self.assertFalse(catalog["member_a_v3_gate"]["tasks"]["chase_db1"]["available"])

    def test_faz_inference_comparison_export_and_full_test_evidence(self):
        ids = ("otsu", "adaptive_threshold", "otsu_v2", "adaptive_threshold_v2", "member_a_v3")
        catalog = {m["id"]: m for m in self.client.get("/api/models").json()["models"]}
        for model in ids:
            with self.subTest(model=model):
                self.assertTrue(catalog[model]["tasks"]["octa500_faz"]["available"])
                response = self.client.post("/api/segment", json=dict(
                    task="octa500_faz", model=model, image=self.image, gt=self.gt))
                self.assertEqual(response.status_code, 200, response.text)
                result = response.json()
                validate_mask(decode(result["mask_png"].split(",")[1], is_mask=True), (64, 83))
                self.assertEqual(result["device"], "cpu")
                self.assertEqual(result["prompt_source"], "none")
                self.assertEqual(self.client.get("/api/export/" + result["run_id"]).status_code, 200)
        response = self.client.post("/api/compare", json=dict(
            task="octa500_faz", models=list(ids), image=self.image, gt=self.gt))
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(len(response.json()["results"]), 5)
        for result in response.json()["results"]:
            self.assertNotIn("error", result)
        evidence = [r for r in self.client.get("/api/benchmarks").json()["rows"]
                    if r["experiment_id"].startswith("A-FAZ-")]
        self.assertEqual(len(evidence), 5)
        for row in evidence:
            self.assertEqual(int(row["all_n_images"]), 50)
            self.assertEqual(row["evidence_source"], "local_full_test")
        self.assertFalse(catalog["member_a_v3_gate"]["tasks"]["octa500_faz"]["available"])

    def test_unsupported_task_prompts_and_gt(self):
        for change in (dict(task="unknown_task"), dict(boxes=[[0, 0, 5, 5]]),
                       dict(gt=png_uri(np.zeros((2, 2), dtype=np.uint8)).split(",")[1])):
            payload = dict(task="chase_db1", model="member_a_v3", image=self.image)
            payload.update(change)
            response = self.client.post("/api/segment", json=payload)
            self.assertEqual(response.status_code, 400, response.text)

    def test_two_families_four_versions_preserve_extension_access(self):
        from web.backend import services

        catalog = self.client.get("/api/models").json()["models"]
        a_models = [m for m in catalog if m["owner"] == "成员 A"]
        visible = [m["id"] for m in a_models if m.get("web_visible", True)]
        self.assertEqual(visible, ["otsu", "adaptive_threshold", "otsu_v2", "adaptive_threshold_v2"])
        for task in (*TASK_IDS, "octa500_faz"):
            native = "member_a_v3_gate" if task == "ultrasound" else "member_a_v3"
            payload = dict(task=task, image=self.image, gt=self.gt)
            original = self.client.post("/api/segment", json=dict(payload, model=native))
            presented = self.client.post("/api/segment", json=dict(payload, model="traditional_improved"))
            self.assertEqual(presented.status_code, 200, presented.text)
            self.assertEqual(original.status_code, 200, original.text)
            actual = presented.json()
            self.assertEqual(actual["mask_png"], original.json()["mask_png"])
            self.assertEqual(actual["config_sha256"], original.json()["config_sha256"])
            self.assertEqual(actual["implementation_model_id"], native)
            self.assertEqual(actual["model_id"], "traditional_improved")
            exported = self.client.get("/api/export/" + actual["run_id"]).json()
            self.assertEqual(exported["implementation_model_id"], native)
            # Restrict this test to A's real algorithms; no neural model mock is
            # needed to prove the default comparison omits archived variants.
            with patch.object(services, "get_models", return_value=a_models):
                compared = self.client.post("/api/compare", json=payload).json()["results"]
            self.assertEqual([r["model_id"] for r in compared], visible)
            self.assertTrue(all("error" not in r for r in compared))
