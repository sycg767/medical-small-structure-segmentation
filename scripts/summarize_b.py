"""Check the 16 selected B runs without access to private images or weights."""
import argparse
import csv
import hashlib
import io
import json
import sys
from itertools import product
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.member_b import MODEL_IDS, TASK_IDS, VERSIONS
from shared.contracts import SPEC_VERSION
from shared.dataset import release_pins, sha256
from shared.paths import ROOT

BASE = ROOT / "results/member_b"
METRICS = ("dice", "iou", "precision", "recall", "hd95")


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def render():
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["experiment_id", "model_id", "task_id", "n_images", "n_patients",
                     *METRICS, "hd95_valid_images", "positive_dice", "negative_fp",
                     "positive_empty", "best_epoch", "config_path", "summary_path"])
    check(len(VERSIONS) == 16 and len({r[0] for r in VERSIONS.values()}) == 16, "B matrix")
    for task, model in product(TASK_IDS, MODEL_IDS):
        name = f"{model}_{task}"
        eid, digest = VERSIONS[name]
        cfg_path = ROOT / "configs" / (name + ".json")
        folder = BASE / eid
        cfg = json.loads(cfg_path.read_bytes())
        run = json.loads((folder / "run_meta.json").read_bytes())
        original = json.loads((folder / "config.json").read_bytes())
        summary_path = folder / "summary.json"
        summary = json.loads(summary_path.read_bytes())
        for obj in (cfg, run):
            check((obj["model_id"], obj["task_id"], obj["experiment_id"]) == (model, task, eid), eid)
        check(run["status"] == "PASS" and run["split"] == "test" and run["prompt_mode"] == "none", eid)
        check(sha256(folder / "config.json") == run["config_sha256"], eid)
        check(run["checkpoint_sha256"] == cfg["checkpoint_sha256"], eid)
        check(cfg["checkpoint_path"] == f"checkpoints/{model}/{task}/{eid}.pt", eid)
        check(str(cfg["spec_version"]) == run["evaluation_version"] == SPEC_VERSION, eid)
        for obj in (original, cfg):
            settings = {k: v for k, v in obj.items() if k not in ("checkpoint_path", "experiment_id")}
            raw = json.dumps(settings, sort_keys=True, allow_nan=False).encode()
            check(hashlib.sha256(raw).hexdigest() == digest, eid)
        if task == "octa500_3m_faz":
            check(cfg["target"] == "faz_mask", eid)
            split = "8b17624a176a5892a3a0f43ebda1f400ce767518eb645bdeaab0aa664ef1b97e"
        else:
            split = release_pins(task)["splits.csv"]
        check(split == run["splits_sha256"], eid)
        a, pos = summary["all"], summary["gt_positive"]
        check(a["n_images"] == run["completed_samples"] == run["expected_samples"], eid)
        check(run["failed_samples"] == 0 and summary["hd95_unit"] == "px", eid)
        check((a["n_images"], a["n_patients"], pos["n_images"]) == {
            "chase_db1": (8, 4, 8), "duke_dme": (22, 2, 16),
            "ultrasound": (813, 7, 325), "octa500_3m_faz": (40, 40, 40)
        }[task], eid)
        writer.writerow([eid, model, task, a["n_images"], a["n_patients"],
                         *(a["metrics"][k]["patient_macro"] for k in METRICS),
                         a["metrics"]["hd95"]["n_valid_images"], pos["metrics"]["dice"]["patient_macro"],
                         a["n_negative_false_positives"], a["n_complete_misses"], cfg["best_epoch"],
                         cfg_path.relative_to(ROOT).as_posix(), summary_path.relative_to(ROOT).as_posix()])
    return buf.getvalue()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    dest = BASE / "benchmark_summary.csv"
    result = render()
    if p.parse_args().check:
        check(dest.read_text(encoding="utf-8") == result, "B benchmark is stale")
    else:
        dest.write_text(result, encoding="utf-8", newline="\n")
    print("Verified 16 B experiments")
