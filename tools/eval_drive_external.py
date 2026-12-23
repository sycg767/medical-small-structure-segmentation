"""Zero-shot cross-dataset external validation: CHASE_DB1 models -> DRIVE test set (n=20)."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from models.medsam.adapter import load_model as load_base_model
from models.medsam.automatic_prompts import candidate_prompt
from models.medsam.multiscale import load_model as load_multiscale_model
from shared.metrics import evaluate
from shared.paths import ROOT

DRIVE_TEST_DIR = ROOT / "datasets" / "DRIVE_external" / "test"
OUT_DIR = ROOT / "results" / "member_c" / "external_drive_eval"


def load_drive_cases() -> list[dict[str, Any]]:
    cases = []
    for idx in range(1, 21):
        cid = f"{idx:02d}"
        img_path = DRIVE_TEST_DIR / "images" / f"{cid}_test.tif"
        gt1_path = DRIVE_TEST_DIR / "1st_manual" / f"{cid}_manual1.gif"
        gt2_path = DRIVE_TEST_DIR / "2nd_manual" / f"{cid}_manual2.gif"
        with Image.open(img_path) as im:
            image = np.asarray(im.convert("RGB"), dtype=np.uint8)
        with Image.open(gt1_path) as im:
            gt1 = (np.asarray(im.convert("L"), dtype=np.uint8) > 127).astype(np.uint8)
        with Image.open(gt2_path) as im:
            gt2 = (np.asarray(im.convert("L"), dtype=np.uint8) > 127).astype(np.uint8)
        cases.append({"case_id": cid, "image": image, "gt1": gt1, "gt2": gt2})
    return cases


def summarize_metrics(per_case: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"n_cases": len(per_case)}
    for key in ("dice", "iou", "precision", "recall", "hd95"):
        vals = [float(c[key]) for c in per_case if c.get(key) is not None]
        out[key] = {
            "mean": float(np.mean(vals)) if vals else None,
            "std": float(np.std(vals, ddof=0)) if vals else None,
            "median": float(np.median(vals)) if vals else None,
            "min": float(np.min(vals)) if vals else None,
            "max": float(np.max(vals)) if vals else None,
            "valid_n": len(vals),
        }
    return out


def main() -> None:
    import torch

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    cases = load_drive_cases()
    print(f"Loaded {len(cases)} DRIVE test cases (shape={cases[0]['image'].shape}), device={device}")

    # Load frozen CHASE_DB1 auto-prompt strategy (2x2 retinal_quadrants, image-only, zero DRIVE tuning)
    base_cfg = json.loads((ROOT / "results" / "member_c" / "C-EXP-001" / "config.json").read_text(encoding="utf-8-sig"))
    strategy = base_cfg["prompt_strategy"]

    # 1. Human inter-observer reference (2nd_manual vs 1st_manual)
    human_cases = []
    for c in cases:
        m = evaluate(c["gt2"], c["gt1"])
        human_cases.append({"case_id": c["case_id"], **m})
    human_summary = summarize_metrics(human_cases)
    print(
        f"[Human 2nd Observer] Dice={human_summary['dice']['mean']:.4f} ± {human_summary['dice']['std']:.4f}, "
        f"IoU={human_summary['iou']['mean']:.4f}, HD95={human_summary['hd95']['mean']:.2f} px"
    )

    # 2. Evaluate MedSAM baseline + CHASE_DB1 fine-tuned models zero-shot on DRIVE
    models_spec = [
        ("C-EXP-001", "原版 MedSAM（官方冻结基线）", ROOT / "results/member_c/C-EXP-001/config.json", "base"),
        ("C-EXP-007", "CHASE_DB1 解码器微调", ROOT / "results/member_c/C-EXP-007/config.json", "base"),
        ("C-EXP-012", "CHASE_DB1 Joint LoRA（第一轮）", ROOT / "results/member_c/C-EXP-012/config.json", "base"),
        ("C-EXP-015", "CHASE_DB1 多尺度 Joint LoRA（最优）", ROOT / "results/member_c/C-EXP-015/config.json", "multiscale"),
    ]

    all_results: dict[str, Any] = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "source_task": "chase_db1",
        "target_dataset": "DRIVE test (20 cases, 565x584, 1st_manual GT)",
        "zero_shot_protocol": "Frozen CHASE_DB1 checkpoints & 2x2 retinal_quadrants auto-prompt; zero DRIVE training/tuning/FOV-mask",
        "human_2nd_observer": {"summary": human_summary, "per_case": human_cases},
        "models": [],
    }

    for exp_id, label, cfg_path, loader_kind in models_spec:
        print(f"\nRunning {exp_id} ({label})...")
        if loader_kind == "multiscale":
            predictor = load_multiscale_model(task_id="chase_db1", device=device, config_path=cfg_path)
        else:
            predictor = load_base_model(task_id="chase_db1", device=device, config_path=cfg_path)

        per_case = []
        times_ms = []
        for c in cases:
            prompt = candidate_prompt(c["image"], strategy)
            if device.startswith("cuda"):
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            pred = predictor.predict(c["image"], prompt=prompt)
            if device.startswith("cuda"):
                torch.cuda.synchronize(device)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            times_ms.append(dt_ms)
            m = evaluate(pred, c["gt1"])
            per_case.append({"case_id": c["case_id"], "infer_ms": round(dt_ms, 1), **m})

        summary = summarize_metrics(per_case)
        summary["mean_infer_ms"] = round(float(np.mean(times_ms)), 1)
        print(
            f"  => Dice={summary['dice']['mean']:.4f} ± {summary['dice']['std']:.4f} | "
            f"IoU={summary['iou']['mean']:.4f} | Prec={summary['precision']['mean']:.4f} | "
            f"Rec={summary['recall']['mean']:.4f} | HD95={summary['hd95']['mean']:.2f} px | "
            f"Time={summary['mean_infer_ms']} ms/img"
        )
        all_results["models"].append({
            "source_exp_id": exp_id,
            "label": label,
            "config_path": str(cfg_path.relative_to(ROOT)).replace("\\", "/"),
            "summary": summary,
            "per_case": per_case,
        })

        # Free VRAM before loading next checkpoint
        del predictor
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_file = OUT_DIR / "drive_zero_shot_summary.json"
    out_file.write_text(json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full external validation summary to {out_file}")


if __name__ == "__main__":
    main()
