import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from shared.dataset import RELEASES, FrozenDataset, load_sample, read_manifest, read_samples, release_pins, sha256


class FrozenDatasetTests(unittest.TestCase):
    def test_all_frozen_releases(self):
        counts = {"chase_db1": 28, "duke_dme": 110, "ultrasound": 5558}
        for task, expected in counts.items():
            with self.subTest(task=task):
                rows, files, result = read_manifest(RELEASES / task, task, pins=release_pins(task))
                self.assertEqual(len(rows), expected)
                self.assertEqual(len(files), 2 * expected)
                self.assertEqual(result["status"], "MANIFEST_VERIFIED")

    def test_patient_leak_detected_before_opening_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "splits.csv"
            path.write_text("sample_id,patient_id,image_path,mask_path,split,height,width,has_foreground\n"
                            "s1,p1,images/s1.png,masks/s1.png,train,3,4,1\n"
                            "s2,p1,images/s2.png,masks/s2.png,test,3,4,1\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Patient crosses splits"):
                read_samples(Path(tmp), "train")

    def test_loader_with_synthetic_original_space_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "chase_db1"
            (root / "images").mkdir(parents=True)
            (root / "masks").mkdir()
            image = np.arange(12, dtype=np.uint8).reshape(3, 4)
            gt = np.zeros_like(image)
            gt[1, 1] = 255
            Image.fromarray(image).save(root / "images/s1.png")
            Image.fromarray(gt).save(root / "masks/s1.png")
            (root / "splits.csv").write_text("sample_id,patient_id,image_path,mask_path,split,height,width,has_foreground\n"
                                             "s1,p1,images/s1.png,masks/s1.png,val,3,4,1\n", encoding="utf-8")
            dataset = FrozenDataset("chase_db1", "val", root=tmp)
            self.assertEqual(len(dataset), 1)
            rgb, mask, row = dataset[0]
            self.assertEqual(rgb.shape, (3, 4, 3))
            np.testing.assert_array_equal(rgb[:, :, 0], image)
            np.testing.assert_array_equal(mask, gt // 255)
            Image.fromarray(np.full_like(image, 128)).save(root / "masks/s1.png")
            with self.assertRaisesRegex(ValueError, "Invalid mask values"):
                load_sample(root, row)

    def test_release_rejects_tampered_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pins = release_pins("chase_db1")
            for name in pins:
                shutil.copyfile(RELEASES / "chase_db1" / name, root / name)
            meta_path = root / "dataset_meta.json"
            meta = json.loads(meta_path.read_bytes())
            meta["dataset_version"] = "alternate"
            meta_path.write_text(json.dumps(meta), encoding="utf-8")
            self.assertNotEqual(sha256(meta_path), pins["dataset_meta.json"])
            with self.assertRaisesRegex(ValueError, "SHA256 does not match"):
                read_manifest(root, "chase_db1", pins=pins)
