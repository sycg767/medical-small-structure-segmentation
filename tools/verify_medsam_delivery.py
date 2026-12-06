"""Verify frozen MedSAM results and regenerate the member C results table."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from shared.aggregate import summarize
from shared.contracts import Prompt, TASK_IDS, validate_prompt
from shared.metrics import evaluate
from tools.verify_dataset import sha256

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
NAMES = dict(chase_db1="CHASE_DB1", duke_dme="Duke DME", ultrasound="Ultrasound")
METRICS = ("dice", "iou", "precision", "recall", "hd95")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def png_mask(path, shape):
    with Image.open(path) as im:
        pixels = np.array(im)
        if im.mode != "L" or pixels.shape != shape or not np.isin(pixels, (0, 255)).all():
            raise ValueError(f"Invalid original-space PNG mask: {path}")
    return (pixels != 0).astype(np.uint8)


def verify_run(task):
    output = ROOT / "experiments" / f"C_medsam_{task}_auto_001"
    dataset = ROOT / "datasets" / task
    meta, contracted = [read_json(output / f"{name}.json") for name in ("run_meta", "summary")]
    receipt = read_json(REPORTS / "member_C" / f"{task}_release_v1.json")
    if (meta["status"] != "PASS" or contracted["status"] != "PASS" or meta["device"] != "cuda:0"
            or meta["dataset_version"] != receipt["dataset_version"] or meta["failed_samples"] != 0
            or meta["prompt_mode"] != "auto" or meta["split"] != "test" or meta["spec_version"] != "1.3"):
        raise ValueError(f"Not a complete frozen CUDA test: {task}")
    pins = {"splits.csv": meta["splits_sha256"], "dataset_files.sha256": meta["dataset_files_sha256"],
            "dataset_meta.json": meta["dataset_meta_sha256"]}
    if pins != receipt["hashes"] or any(sha256(dataset / name) != digest for name, digest in pins.items()):
        raise ValueError(f"Release digest mismatch: {task}")
    if sha256(output / "config.json") != meta["config_sha256"]:
        raise ValueError(f"Run config digest mismatch: {task}")
    plan = read_json(output / "config.json")["prompt_strategy"]
    if plan["selection_split_sha256"] != pins["splits.csv"]:
        raise ValueError(f"Source validation split mismatches test release: {task}")

    manifest = {row["sample_id"]: row for row in read_csv(dataset / "splits.csv") if row["split"] == "test"}
    exported = read_csv(output / "per_sample.csv")
    prompts = [json.loads(line) for line in (output / "prompts.jsonl").read_text(encoding="utf-8").splitlines()]
    expected = set(manifest)
    if (len(exported) != len(prompts) or len(exported) != len(expected)
            or meta["completed_samples"] != len(expected) or meta["expected_samples"] != len(expected)
            or {row["sample_id"] for row in exported} != expected
            or {prompt["sample_id"] for prompt in prompts} != expected
            or {path.stem for path in (output / "predictions").glob("*.png")} != expected):
        raise ValueError(f"Prediction or log coverage mismatch: {task}")
    typed = []
    by_patient = defaultdict(list)
    for row, trace in zip(exported, prompts, strict=True):
        sid = row["sample_id"]
        source = manifest[sid]
        h, w = int(source["height"]), int(source["width"])
        if (row["status"] != "ok" or row["patient_id"] != source["patient_id"] or sid != trace["sample_id"]
                or trace["source"] != "auto" or trace["strategy_id"] != plan["strategy_id"]):
            raise ValueError(f"Wrong row or prompt metadata: {task}/{sid}")
        prompt = Prompt(tuple(tuple(box) for box in trace["boxes"]), trace["source"])
        validate_prompt(prompt, (h, w))
        prediction = output / "predictions" / f"{sid}.png"
        if sha256(prediction) != read_json(output / "records" / f"{sid}.json")["prediction_sha256"]:
            raise ValueError(f"Prediction changed: {task}/{sid}")
        gt = png_mask(dataset / source["mask_path"], (h, w))
        actual = evaluate(png_mask(prediction, (h, w)), gt)
        if any(row[key] != ("" if value is None else str(value)) for key, value in actual.items()):
            raise ValueError(f"Metrics mismatch: {task}/{sid}")
        complete = {"sample_id": sid, "patient_id": row["patient_id"], "status": "ok", **actual}
        typed.append(complete)
        by_patient[row["patient_id"]].append(complete)
    reproduced = summarize(typed, expected_sample_ids=expected)
    if any(reproduced[key] != contracted[key] for key in reproduced):
        raise ValueError(f"Published summary mismatch: {task}")
    patient_file = output / "per_patient.csv"
    with patient_file.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("patient_id", "subset", "n_images", *METRICS, "hd95_valid_images"))
        for patient, rows in sorted(by_patient.items()):
            groups = summarize(rows)
            for subset in ("all", "gt_positive"):
                group = groups[subset]
                writer.writerow((patient, subset, group["n_images"],
                                 *(group["metrics"][key]["patient_macro"] for key in METRICS),
                                 group["metrics"]["hd95"]["n_valid_images"]))
    return dict(meta=meta, summary=contracted, summary_path=(output / "summary.json").relative_to(ROOT).as_posix())


def update_matrix(runs):
    matrix = REPORTS / "final_matrix.csv"
    rows = read_csv(matrix)
    if len(rows) != 15 or len({(row["model_id"], row["task_id"]) for row in rows}) != 15:
        raise ValueError("Expected the five-model, three-task matrix")
    for row in rows:
        if row["owner"] == "C" and row["model_id"] == "medsam":
            run = runs[row["task_id"]]
            meta = run["meta"]
            row.update(run_id=meta["run_id"], dataset_version=meta["dataset_version"],
                       splits_sha256=meta["splits_sha256"], prompt_mode="auto", status="PASS",
                       summary_path=run["summary_path"], issue="")
        elif row["status"] == "BLOCKED" and row["issue"] == "待成员交接与冻结数据；暂无正式结果":
            row["issue"] = "待成员交接适配器、配置及正式结果"
    temporary = matrix.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(matrix)


def write_report(runs):
    lines = ["# 成员 C · MedSAM 测试结果", "",
             "官方 ViT-B 权重在本机 RTX 3060 `cuda:0` 执行。每套数据使用冻结验证集确定自动提示，测试阶段固定该协议。以下指标按病例等权宏平均，HD95 使用原图像素。",
             ""]
    for subset, label in (("all", "完整测试集"), ("gt_positive", "GT 阳性子集")):
        lines.extend([f"## {label}", "", "| 任务 | 病例 | 图像 | Dice | IoU | Precision | Recall | HD95 (px) | HD95 有效图像 |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for task, run in runs.items():
            item = run["summary"][subset]
            values = []
            for metric in METRICS:
                value = item["metrics"][metric]["patient_macro"]
                values.append("N/A" if value is None else f"{value:.4f}")
            count = item["metrics"]["hd95"]["n_valid_images"]
            lines.append(f'| {NAMES[task]} | {item["n_patients"]} | {item["n_images"]} | {" | ".join(values)} | {count}/{item["n_images"]} |')
        lines.extend(["", ""])
    lines.extend(["## 提示、失败与本地证据", ""])
    for task, run in runs.items():
        summary = run["summary"]
        empty = summary["all"]["empty_cases"]
        negatives = summary["all"]["n_images"] - summary["all"]["n_gt_positive_images"]
        false_positives = f'阴性帧误报 {empty["pred_only"]}/{negatives} 帧' if negatives else "测试集无阴性帧"
        run_dir = str(Path(run["summary_path"]).parent).replace("\\", "/")
        lines.append(f'- **{NAMES[task]}** 使用 `{summary["strategy_id"]}`，平均提示加推理耗时 '
                     f'{summary["mean_timing_ms"]["total_ms"]:.0f} ms，空预测漏检 {empty["gt_only"]} 帧，'
                     f'{false_positives}。 '
                     f'[汇总](../{run["summary_path"]}) · [逐图数据](../{run_dir}/per_sample.csv) · '
                     f'[逐病例数据](../{run_dir}/per_patient.csv) · [本地失败样例索引](../{run_dir}/examples/index.json)')
    lines.extend(["", "自动提示对 Ultrasound 的所有阴性测试帧均产生前景预测，需结合该误报和 HD95 覆盖率解读。Duke DME 测试仅含两名患者。各任务的逐病例表保留患者间差异。", "",
                  "冻结清单、数据版本及其他成员校验状态见 [三套数据同步记录](data_sync_C.md)。"])
    path = REPORTS / "medsam_results_C.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    runs = {}
    for task in TASK_IDS:
        runs[task] = verify_run(task)
        print(f"PASS {task}: {runs[task]['meta']['completed_samples']} predictions, prompt and metric recomputation verified", flush=True)
    write_report(runs)
    update_matrix(runs)
