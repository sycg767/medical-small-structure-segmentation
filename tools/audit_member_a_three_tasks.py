"""Audit member A's three frozen tasks without tuning or changing production.

Re-evaluate 16 delivered configurations on complete test sets; verify pinned
image/mask bytes and upload decoding; compare sampled original/current/Web
predictions; isolate Duke V3's white-pixel reset as a diagnostic only.
"""

import argparse
import ast
import base64
import csv
import hashlib
import importlib
import json
import platform
import sys
import threading
import time
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import PIL
import scipy
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from models import member_a_v3 as v3
from models.traditional import _select_channel
from shared.aggregate import summarize
from shared.contracts import TASK_IDS, validate_mask
from shared.dataset import FrozenDataset, read_manifest, release_pins, sha256
from shared.metrics import METRICS, evaluate
from web.app import decode, png_uri
from web.backend.services import run_segment


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def compare_summary(actual, expected):
    differences = []
    def walk(a, b, prefix):
        if isinstance(b, dict):
            for key, value in b.items():
                if key not in a:
                    differences.append(dict(field=prefix + key, actual="missing", expected=value))
                else:
                    walk(a[key], value, prefix + key + ".")
        elif isinstance(b, (int, float)) and a is not None:
            if abs(a - b) > 1e-10:
                differences.append(dict(field=prefix.rstrip("."), actual=a, expected=b, delta=a-b))
        elif a != b:
            differences.append(dict(field=prefix.rstrip("."), actual=a, expected=b))
    for subset in ("all", "gt_positive"):
        walk(actual[subset], expected[subset], subset + ".")
    return differences


def specifications(archive):
    specs = []
    for i in range(1, 13):
        eid = f"A-EXP-{i:03d}"
        prefix = f"project/results/member_a/{eid}/"
        run = json.loads(archive.read(prefix + "run_meta.json"))
        model, task = run["model_id"], run["task_id"]
        suffix = "_enhanced_v1" if i > 6 else ""
        config_path = f"configs/{model}_{task}{suffix}.json"
        assert (ROOT / config_path).read_bytes() == archive.read("project/" + config_path)
        specs.append(dict(id=eid, task=task, base=model, web=model + ("_v2" if i > 6 else ""),
                          config_path=config_path, run=run,
                          expected=json.loads(archive.read(prefix + "summary.json"))))
    for task in TASK_IDS:
        prefix = f"project/outputs/A_V3_20261221_154434/{task}/"
        config_path = f"configs/member_a_v3_{task}.json"
        assert (ROOT / config_path).read_bytes() == archive.read(prefix + "config.json")
        specs.append(dict(id="A-V3-" + task, task=task, base="member_a_v3", web="member_a_v3",
                          config_path=config_path, expected=json.loads(archive.read(prefix + "summary.json"))))
    prefix = "project/outputs/A_V3_20261221_154434/gate_ablation/ultrasound/"
    config_path = "configs/member_a_v3_gate_ultrasound.json"
    assert (ROOT / config_path).read_bytes() == archive.read(prefix + "config.json")
    specs.append(dict(id="A-V3-ultrasound-gate", task="ultrasound", base="member_a_v3", web="member_a_v3_gate",
                      config_path=config_path, expected=json.loads(archive.read(prefix + "summary.json"))))
    return specs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3, choices=(1, 2, 3))
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    lock = threading.Lock()
    def log(event, **values):
        line = json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(), event=event, **values), ensure_ascii=False)
        with lock:
            with (out / "run.log").open("a", encoding="utf-8") as stream:
                stream.write(line + "\n")
            print(line, flush=True)

    with zipfile.ZipFile(ROOT / "Member_A_Final_V3.zip") as archive:
        specs = specifications(archive)
        original_v3_source = archive.read("project/models/member_a_v3.py").decode("utf-8-sig")
        assert archive.read("project/models/traditional.py") == (ROOT / "models/traditional.py").read_bytes()
        parent = json.loads(archive.read("project/outputs/A_V3_20261221_154434/run_meta.json"))
    original_ns = {"__name__": "_member_a_audit_original"}
    exec(compile(original_v3_source, "member_a_delivery_v3.py", "exec"), original_ns)
    current_hashes = {s["config_path"]: sha256(ROOT / s["config_path"]) for s in specs}
    source_files = ["tools/audit_member_a_three_tasks.py", "models/traditional.py", "models/member_a_v3.py",
                    "models/otsu/adapter.py", "models/adaptive_threshold/adapter.py", "shared/dataset.py",
                    "shared/metrics.py", "shared/aggregate.py", "web/app.py", "web/backend/traditional_service.py"]
    metadata = dict(status="RUNNING", created_utc=datetime.now(timezone.utc).isoformat(),
                    purpose="Full fixed-config reproduction and input/preprocessing audit; no retuning",
                    archive_sha256=sha256(ROOT / "Member_A_Final_V3.zip"), config_sha256=current_hashes,
                    source_sha256={f: sha256(ROOT / f) for f in source_files},
                    shared_source_matches_delivery={f: sha256(ROOT/f) == h for f, h in parent["source_sha256"].items()
                                                    if f.startswith(("shared/", "scripts/"))},
                    environment=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                                     pillow=PIL.__version__, opencv=cv2.__version__),
                    device="cpu", workers=args.workers, seed=0)
    save(out / "run_meta.json", metadata)
    data_proofs = {}
    for task in TASK_IDS:
        ds = FrozenDataset(task, "test")
        _, hashes, proof = read_manifest(ds.root, task, pins=release_pins(task))
        shape_counts, mode_counts = Counter(), Counter()
        gray_count = upload_identical = gray_conversion_identical = 0
        white_counts, white_gt_counts = [], []
        image_min, image_max = 255, 0
        for index, row in enumerate(ds.samples):
            for field in ("image_path", "mask_path"):
                assert sha256(ds.root / row[field]) == hashes[row[field]], "Frozen image/mask SHA mismatch"
            image, gt, _ = ds[index]
            path = ds.root / row["image_path"]
            with Image.open(path) as im:
                mode_counts[im.mode] += 1
            upload = decode(base64.b64encode(path.read_bytes()).decode())
            assert np.array_equal(upload, image), "Dataset/Web upload pixels differ"
            upload_gt = decode(base64.b64encode((ds.root / row["mask_path"]).read_bytes()).decode(), is_mask=True)
            assert np.array_equal(upload_gt, gt), "Dataset/Web GT decoding differs"
            upload_identical += 1
            same = np.array_equal(image[:, :, 0], image[:, :, 1]) and np.array_equal(image[:, :, 1], image[:, :, 2])
            gray_count += int(same)
            gray_conversion_identical += int(np.array_equal(_select_channel(image, "gray"), image[:, :, 1]))
            shape_counts[str(image.shape)] += 1
            image_min, image_max = min(image_min, int(image.min())), max(image_max, int(image.max()))
            white = image[:, :, 1] == 255
            white_counts.append(int(white.sum()))
            white_gt_counts.append(int((white & gt.astype(bool)).sum()))
        data_proofs[task] = dict(**proof, verified_test_files=2*len(ds), shapes=dict(shape_counts),
                                 image_modes=dict(mode_counts), intensity_range=[image_min,image_max],
                                 identical_rgb_channels=gray_count, web_input_and_gt_identical=upload_identical,
                                 gray_conversion_equals_green=gray_conversion_identical,
                                 white_pixel_counts=white_counts, white_pixels_in_gt=white_gt_counts)
        log("data_verified", task=task, test_samples=len(ds), gray_triplets=gray_count, web_pixels_identical=upload_identical)
    save(out / "data_audit.json", data_proofs)

    def run_one(spec):
        started = time.perf_counter()
        task = spec["task"]
        ds = FrozenDataset(task, "test")
        module = v3 if spec["base"] == "member_a_v3" else importlib.import_module(f"models.{spec['base']}.adapter")
        model = module.load_model(task_id=task, device="cpu", config_path=ROOT / spec["config_path"])
        config = json.loads((ROOT / spec["config_path"]).read_bytes())
        original_model = original_ns["Predictor"](task, config["settings"]) if spec["base"] == "member_a_v3" else model
        directory = out / spec["id"]
        directory.mkdir()
        predictions = directory / "predictions"
        predictions.mkdir()
        records, parity = [], []
        selected = {0, len(ds)//2, len(ds)-1}
        for positive in ("0", "1"):
            idx = next((i for i,r in enumerate(ds.samples) if r["has_foreground"] == positive), None)
            if idx is not None:
                selected.add(idx)
        for i, (image, gt, row) in enumerate(ds):
            before = hashlib.sha256(image.tobytes()).digest()
            mask = model.predict(image)
            validate_mask(mask, image.shape[:2])
            assert hashlib.sha256(image.tobytes()).digest() == before, "Predictor mutated input"
            Image.fromarray(mask*255).save(predictions / (row["sample_id"] + ".png"))
            records.append(dict(sample_id=row["sample_id"], patient_id=row["patient_id"], status="ok", **evaluate(mask,gt)))
            if i in selected:
                web = run_segment(dict(task=task, model=spec["web"], image=png_uri(image).split(",")[1],
                                       gt=png_uri(gt*255).split(",")[1]), "cuda:999", False)
                from_web = decode(web["mask_png"].split(",")[1], is_mask=True)
                original = original_model.predict(image)
                assert np.array_equal(mask, from_web), "Current/Web masks differ"
                assert np.array_equal(mask, original), "Original/current masks differ on parity sample"
                assert web["config_sha256"] == current_hashes[spec["config_path"]]
                parity.append(row["sample_id"])
            if len(ds) > 100 and (i+1) % 200 == 0:
                log("progress", experiment=spec["id"], completed=i+1, expected=len(ds))
        summary = summarize(records, expected_sample_ids={r["sample_id"] for r in ds.samples})
        differences = compare_summary(summary, spec["expected"])
        save(directory / "summary.json", summary)
        save(directory / "comparison.json", dict(matches_delivery=not differences, differences=differences,
                                                  original_and_web_parity_sample_ids=parity))
        table(directory / "per_sample.csv", records)
        line = dict(experiment=spec["id"], task=task, model=spec["web"], n_images=len(ds),
                    delivered_dice=spec["expected"]["all"]["metrics"]["dice"]["patient_macro"],
                    reproduced_dice=summary["all"]["metrics"]["dice"]["patient_macro"],
                    full_summary_matches=not differences, differing_fields=len(differences),
                    parity_samples=len(parity), elapsed_seconds=round(time.perf_counter()-started,2))
        log("completed", **line)
        return line

    completed=[]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs=[pool.submit(run_one, spec) for spec in specs]
        for future in as_completed(jobs):
            completed.append(future.result())
            table(out / "reproduction.csv", sorted(completed,key=lambda row:row["experiment"]))

    # Isolate exactly one historical preprocessing statement without editing
    # production. It is not a proposed fix, selected recipe, or new benchmark.
    tree = ast.parse(original_v3_source)
    function = next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name == "fluid_features")
    removed = [n for n in function.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Subscript)
               and isinstance(n.targets[0].slice,ast.Compare)]
    assert len(removed)==1
    function.body=[n for n in function.body if n not in removed]
    diag_ns=dict(original_ns)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[function],type_ignores=[])), "duke_white_reset_diagnostic.py", "exec"),diag_ns)
    cfg=json.loads((ROOT/"configs/member_a_v3_duke_dme.json").read_bytes())
    diagnostic_rows=[]
    for image,gt,row in FrozenDataset("duke_dme","test"):
        features=diag_ns["fluid_features"](image[:,:,1].astype("f"))
        mask=diag_ns["duke"](features,**cfg["settings"]).astype(np.uint8)
        diagnostic_rows.append(dict(sample_id=row["sample_id"],patient_id=row["patient_id"],status="ok",**evaluate(mask,gt)))
    diag=summarize(diagnostic_rows)
    save(out/"duke_without_white_reset_summary.json",diag)
    table(out/"duke_without_white_reset_per_sample.csv",diagnostic_rows)
    for name,value in current_hashes.items():
        assert sha256(ROOT/name)==value,"Production config changed"
    metadata.update(status="COMPLETE", completed_utc=datetime.now(timezone.utc).isoformat(),
                    groups=len(completed), test_predictions=sum(r["n_images"] for r in completed),
                    reproduced_groups=sum(r["full_summary_matches"] for r in completed),
                    production_configs_unchanged=True,
                    duke_without_white_reset_dice=diag["all"]["metrics"]["dice"]["patient_macro"])
    save(out/"run_meta.json",metadata)
    log("audit_complete",groups=metadata["groups"],predictions=metadata["test_predictions"],
        reproduced_groups=metadata["reproduced_groups"],duke_without_white_reset_dice=metadata["duke_without_white_reset_dice"])


if __name__=="__main__":
    main()
