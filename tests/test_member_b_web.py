"""Member B four-model contract, standalone U-Net adapter, and real Web integration tests."""

from __future__ import annotations

import importlib.util
import unittest
from unittest.mock import patch

import numpy as np

from shared.contracts import Prompt, TASK_IDS, validate_mask
from shared.paths import ROOT
from shared.registry import settings as registry_settings
from web.app import decode, png_uri
from web.backend import member_b_service

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_API = all(importlib.util.find_spec(m) is not None for m in ("fastapi", "httpx"))
HAS_HANDOFF = (member_b_service.handoff_root() / "b_models" / "__init__.py").is_file()
HAS_UNET_CKPTS = all(
    (ROOT / f"checkpoints/unet/{task}/B-EXP-00{idx}.pt").is_file()
    for idx, task in enumerate(TASK_IDS, start=1)
)


class MemberBStateRemapTests(unittest.TestCase):
    def test_segformer_modular_key_remap_roundtrip_and_noop(self):
        legacy_state = {
            "mean": 1,
            "net.segformer.encoder.patch_embeddings.0.proj.weight": 2,
            "net.segformer.encoder.block.2.5.layer_norm_1.weight": 3,
            "net.segformer.encoder.block.2.5.layer_norm_2.bias": 4,
            "net.segformer.encoder.block.2.5.attention.self.query.weight": 5,
            "net.segformer.encoder.block.2.5.attention.self.key.bias": 6,
            "net.segformer.encoder.block.2.5.attention.self.value.weight": 7,
            "net.segformer.encoder.block.2.5.attention.output.dense.weight": 8,
            "net.segformer.encoder.block.2.5.attention.self.sr.weight": 9,
            "net.segformer.encoder.block.2.5.attention.self.layer_norm.weight": 10,
            "net.segformer.encoder.block.2.5.mlp.dense1.weight": 11,
            "net.segformer.encoder.block.2.5.mlp.dense2.bias": 12,
            "net.segformer.encoder.layer_norm.3.weight": 13,
            "net.decode_head.linear_c.1.proj.weight": 14,
            "segmenter.net.segformer.encoder.block.0.0.attention.self.query.weight": 15,
        }
        modular_targets = {
            "mean",
            "net.segformer.stages.0.patch_embeddings.proj.weight",
            "net.segformer.stages.2.blocks.5.layernorm_before.weight",
            "net.segformer.stages.2.blocks.5.layernorm_after.bias",
            "net.segformer.stages.2.blocks.5.attention.q_proj.weight",
            "net.segformer.stages.2.blocks.5.attention.k_proj.bias",
            "net.segformer.stages.2.blocks.5.attention.v_proj.weight",
            "net.segformer.stages.2.blocks.5.attention.o_proj.weight",
            "net.segformer.stages.2.blocks.5.attention.sequence_reduction.sequence_reduction.weight",
            "net.segformer.stages.2.blocks.5.attention.sequence_reduction.layer_norm.weight",
            "net.segformer.stages.2.blocks.5.mlp.fc1.weight",
            "net.segformer.stages.2.blocks.5.mlp.fc2.bias",
            "net.segformer.stages.3.layer_norm.weight",
            "net.decode_head.linear_projections.1.proj.weight",
            "segmenter.net.segformer.stages.0.blocks.0.attention.q_proj.weight",
        }
        remapped = member_b_service.remap_segformer_state_dict(legacy_state, modular_targets)
        self.assertEqual(set(remapped.keys()), modular_targets)
        # Legacy target should be a no-op
        noop = member_b_service.remap_segformer_state_dict(legacy_state, set(legacy_state.keys()))
        self.assertIs(noop, legacy_state)


@unittest.skipUnless(HAS_TORCH and HAS_UNET_CKPTS, "PyTorch and U-Net checkpoints are required")
class StandaloneUNetAdapterTests(unittest.TestCase):
    def test_shared_registry_and_standalone_adapter_contract(self):
        from models.unet.adapter import load_model

        image = np.random.default_rng(13).integers(0, 256, (64, 79, 3), dtype=np.uint8)
        original = image.copy()
        for task in TASK_IDS:
            with self.subTest(task=task):
                cfg_path, ckpt_path, expected_sha, _ = registry_settings("unet", task)
                self.assertTrue(cfg_path.is_file())
                self.assertTrue(ckpt_path.is_file())
                self.assertEqual(len(expected_sha), 64)
                predictor = load_model(task_id=task, device="cpu", checkpoint_path=ckpt_path, config_path=cfg_path)
                mask = predictor.predict(image, prompt=None)
                validate_mask(mask, image.shape[:2])
                np.testing.assert_array_equal(image, original)
                with self.assertRaises(ValueError):
                    predictor.predict(image, prompt=Prompt(((1, 1, 10, 10),), "manual"))

    def test_invalid_device_and_cross_task_rejected(self):
        from models.unet.adapter import load_model

        cfg = ROOT / "configs/unet_chase_db1.json"
        with self.assertRaises(ValueError):
            load_model(task_id="ultrasound", device="cpu", config_path=cfg)
        for bad_device in ("invalid", "", "mps"):
            with self.assertRaises(ValueError):
                load_model(task_id="chase_db1", device=bad_device, config_path=cfg)
        with self.assertRaises(RuntimeError):
            load_model(task_id="chase_db1", device="cuda:999", config_path=cfg)


@unittest.skipUnless(HAS_API and HAS_TORCH and HAS_HANDOFF, "FastAPI/httpx/PyTorch/B-handoff required")
class MemberBWebIntegrationTests(unittest.TestCase):
    def setUp(self):
        import torch
        from fastapi.testclient import TestClient
        from web.backend.main import app
        from web.backend.settings import settings

        self.run_device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.device_patch = patch.object(settings, "device", self.run_device)
        self.mock_patch = patch.object(settings, "allow_mock", False)
        self.device_patch.start()
        self.mock_patch.start()
        self.addCleanup(self.device_patch.stop)
        self.addCleanup(self.mock_patch.stop)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)
        rng = np.random.default_rng(2026)
        self.image_b64 = png_uri(rng.integers(0, 256, (96, 112, 3), dtype=np.uint8)).split(",", 1)[1]
        self.gt_b64 = png_uri(np.zeros((96, 112), dtype=np.uint8)).split(",", 1)[1]
        self.faz_b64 = png_uri(rng.integers(0, 256, (304, 304, 3), dtype=np.uint8)).split(",", 1)[1]
        self.faz_gt_b64 = png_uri(np.zeros((304, 304), dtype=np.uint8)).split(",", 1)[1]

    def test_catalog_exposes_all_four_models_and_removes_swin_unet(self):
        catalog = {m["id"]: m for m in self.client.get("/api/models").json()["models"]}
        self.assertNotIn("swin_unet", catalog)
        for model_id in member_b_service.MEMBER_B_MODELS:
            self.assertIn(model_id, catalog)
            self.assertTrue(catalog[model_id].get("web_visible", True))
            self.assertEqual(catalog[model_id]["owner"], "成员 B")
            self.assertFalse(catalog[model_id]["prompt_required"])
            for task_id in ("chase_db1", "duke_dme", "octa500_faz", "ultrasound"):
                st = catalog[model_id]["tasks"][task_id]
                self.assertTrue(st["available"], f"{model_id}/{task_id}: {st.get('reason')}")
                self.assertEqual(len(st["checkpoint_sha256"]), 64)

    def test_segment_compare_export_across_all_four_models_and_tasks(self):
        for task_id in ("chase_db1", "duke_dme", "octa500_faz", "ultrasound"):
            img = self.faz_b64 if task_id == "octa500_faz" else self.image_b64
            gt = self.faz_gt_b64 if task_id == "octa500_faz" else self.gt_b64
            expected_shape = (304, 304) if task_id == "octa500_faz" else (96, 112)
            compared = self.client.post(
                "/api/compare",
                json={
                    "task": task_id,
                    "models": list(member_b_service.MEMBER_B_MODELS),
                    "image": img,
                    "gt": gt,
                },
            )
            self.assertEqual(compared.status_code, 200, compared.text)
            results = compared.json()["results"]
            self.assertEqual(len(results), 4)
            for res in results:
                with self.subTest(task=task_id, model=res["model_id"]):
                    self.assertNotIn("error", res)
                    self.assertFalse(res["mock"])
                    self.assertEqual(res["prompt_source"], "none")
                    self.assertEqual(len(res["config_sha256"]), 64)
                    self.assertEqual(len(res["checkpoint_sha256"]), 64)
                    mask = decode(res["mask_png"].split(",", 1)[1], is_mask=True)
                    validate_mask(mask, expected_shape)

        # Single segment + export check on nnunet FAZ
        single = self.client.post(
            "/api/segment",
            json={"task": "octa500_faz", "model": "nnunet", "image": self.faz_b64, "gt": self.faz_gt_b64},
        )
        self.assertEqual(single.status_code, 200, single.text)
        body = single.json()
        exported = self.client.get(f"/api/export/{body['run_id']}")
        self.assertEqual(exported.status_code, 200)
        self.assertEqual(exported.json()["checkpoint_sha256"], body["checkpoint_sha256"])

    def test_boxes_and_wrong_gt_are_rejected(self):
        for extra in (
            {"boxes": [[2, 2, 20, 20]]},
            {"gt": png_uri(np.zeros((8, 8), dtype=np.uint8)).split(",", 1)[1]},
        ):
            payload = {"task": "chase_db1", "model": "nnunet", "image": self.image_b64, **extra}
            resp = self.client.post("/api/segment", json=payload)
            self.assertEqual(resp.status_code, 400, resp.text)

    def test_benchmarks_include_all_16_member_b_experiments(self):
        rows = self.client.get("/api/benchmarks").json()["rows"]
        b_pass = [r for r in rows if r["owner"] == "B" and r["status"] == "PASS"]
        self.assertEqual(len(b_pass), 16)
        pairs = {(r["model_id"], r["task_id"]) for r in b_pass}
        expected = {
            (m, t)
            for m in member_b_service.MEMBER_B_MODELS
            for t in ("chase_db1", "duke_dme", "octa500_faz", "ultrasound")
        }
        self.assertEqual(pairs, expected)
        # Ensure zero duplicate experiment IDs and no stale swin_unet placeholder rows
        exp_ids = [r["experiment_id"] for r in rows]
        self.assertEqual(len(exp_ids), len(set(exp_ids)))
        self.assertFalse(any(r["model_id"] == "swin_unet" for r in rows))


if __name__ == "__main__":
    unittest.main()
