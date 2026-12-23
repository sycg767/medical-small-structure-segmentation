import importlib
import unittest

from models.member_b import MODEL_IDS, TASK_IDS, load_model
from scripts.summarize_b import BASE, render
from shared.paths import ROOT


class MemberBTests(unittest.TestCase):
    def test_all_configs_and_summaries(self):
        self.assertEqual(render(), (BASE / "benchmark_summary.csv").read_text(encoding="utf-8"))

    def test_entry_points_are_lazy_and_reject_other_tasks(self):
        for mid in MODEL_IDS:
            adapter = importlib.import_module(f"models.{mid}.adapter")
            with self.subTest(mid=mid), self.assertRaises(ValueError):
                adapter.load_model(task_id="octa500", device="cpu")

    def test_explicit_wrong_config_and_checkpoint_rejected(self):
        cfg = ROOT / "configs/unet_chase_db1.json"
        with self.assertRaisesRegex(ValueError, "mismatch"):
            load_model(model_id="unet", task_id="ultrasound", device="cpu", config_path=cfg)
        for mid in MODEL_IDS:
            for tid in TASK_IDS:
                with self.subTest(model=mid, task=tid), self.assertRaisesRegex(ValueError, "Checkpoint mismatch"):
                    load_model(model_id=mid, task_id=tid, device="cpu", checkpoint_path=cfg)
