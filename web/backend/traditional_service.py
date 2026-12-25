"""Web-only variants from member A; the shared five-model contract is unchanged."""

import hashlib
import importlib
import importlib.util
import json
import time
from functools import lru_cache

from models.member_a_faz import METHODS as FAZ_METHODS, validate_config as validate_faz_config
from shared.contracts import SPEC_VERSION, TASK_IDS, validate_mask
from shared.metrics import evaluate
from shared.paths import ROOT
from web.app import decode, png_uri

FAZ_TASK = "octa500_faz"
FAZ_WEB_METHODS = {values[0]: method for method, values in FAZ_METHODS.items()}
FAZ_NAMES = {"otsu": "Otsu · 原版（FAZ）", "adaptive_threshold": "自适应阈值 · 原版（FAZ）",
             "otsu_v2": "Otsu · 改进版（FAZ）", "adaptive_threshold_v2": "自适应阈值 · 改进版（FAZ）",
             "member_a_v3": "传统 V3 · FAZ 区域生长"}
FINAL_MODEL_ID = "traditional_improved"
FINAL_MODEL_NAME = "传统改进（V3）"


def resolve_model(model_id, task_id):
    if model_id == FINAL_MODEL_ID:
        return "member_a_v3_gate" if task_id == "ultrasound" else "member_a_v3"
    return model_id


VARIANTS = {
    "otsu_v2": ("Otsu · 改进版", "otsu", "采用 A 已验证的 V2 增强预处理与后处理，无需提示，使用 CPU。"),
    "adaptive_threshold_v2": ("自适应阈值 · 改进版", "adaptive_threshold", "采用 A 已验证的 V2 增强预处理与后处理，无需提示，使用 CPU。"),
    "member_a_v3": ("传统分割 · V3", "member_a_v3", "按任务采用多尺度血管增强、积液区域约束、FAZ 区域生长或超声局部纹理筛选，使用 CPU。"),
    "member_a_v3_gate": ("传统分割 · V3 超声门控", "member_a_v3", "超声 V3 加入置信度门控，减少部分阴性误检，也可能增加漏检，使用 CPU。"),
}


def variant_settings(model_id, task_id):
    if task_id == FAZ_TASK:
        if model_id not in FAZ_WEB_METHODS:
            raise ValueError("该传统版本不支持 FAZ")
        path = ROOT / "configs" / FAZ_METHODS[FAZ_WEB_METHODS[model_id]][2]
        raw = path.read_bytes()
        validate_faz_config(json.loads(raw.decode("utf-8-sig")), model_id=model_id)
        if model_id == "member_a_v3" and importlib.util.find_spec("cv2") is None:
            raise ImportError("V3 需要 OpenCV，请安装 requirements/traditional.txt")
        return path, hashlib.sha256(raw).hexdigest()
    if model_id not in VARIANTS:
        raise ValueError("未知传统算法版本")
    if task_id not in TASK_IDS:
        raise ValueError("未知传统算法任务")
    if model_id == "member_a_v3_gate" and task_id != "ultrasound":
        raise ValueError("置信度门控版本仅支持超声任务")
    base = VARIANTS[model_id][1]
    name = (f"{base}_{task_id}_enhanced_v1.json" if model_id.endswith("_v2")
            else f"{model_id}_{task_id}.json")
    path = ROOT / "configs" / name
    raw = path.read_bytes()
    config = json.loads(raw.decode("utf-8-sig"))
    if (config.get("model_id"), config.get("task_id"), str(config.get("spec_version"))) != (base, task_id, SPEC_VERSION):
        raise ValueError("传统算法的模型、任务或配置版本不匹配")
    if config.get("checkpoint_path") is not None or config.get("checkpoint_sha256") is not None:
        raise ValueError("传统算法配置不应包含权重")
    if base == "member_a_v3" and importlib.util.find_spec("cv2") is None:
        raise ImportError("V3 需要 OpenCV，请安装 requirements/traditional.txt")
    return path, hashlib.sha256(raw).hexdigest()


def handles(model_id, task_id):
    return model_id == FINAL_MODEL_ID or model_id in VARIANTS or (task_id == FAZ_TASK and model_id in FAZ_WEB_METHODS)


def faz_status(model_id):
    try:
        path, _ = variant_settings(model_id, FAZ_TASK)
        return dict(available=True, reason="", config_path=path.relative_to(ROOT).as_posix(), checkpoint_sha256=None)
    except (OSError, ValueError, ImportError) as error:
        return dict(available=False, reason=str(error), config_path=None, checkpoint_sha256=None)


def catalog(task_ids):
    entries = []
    for model_id, (name, _, description) in VARIANTS.items():
        tasks = {}
        for task in task_ids:
            reason, config_path = "", None
            try:
                path, _ = variant_settings(model_id, task)
                config_path = path.relative_to(ROOT).as_posix()
            except (OSError, ValueError, ImportError, TypeError) as err:
                reason = str(err)
            tasks[task] = dict(available=not reason, reason=reason,
                               config_path=config_path, checkpoint_sha256=None)
        entries.append(dict(id=model_id, name=name, category="传统方法改进", owner="成员 A",
                            prompt_required=False, web_visible=model_id in {"otsu_v2", "adaptive_threshold_v2"}, summary=description, tasks=tasks))
    native = {entry["id"]: entry for entry in entries}
    entries.append(dict(
        id=FINAL_MODEL_ID, name=FINAL_MODEL_NAME, category="传统方法改进", owner="成员 A",
        prompt_required=False, web_visible=False,
        summary="眼底采用血管增强，OCT 采用积液区域约束，FAZ 采用区域生长；超声采用 V3 置信度门控。无需提示，使用 CPU。",
        tasks={task: native[resolve_model(FINAL_MODEL_ID, task)]["tasks"][task].copy() for task in task_ids},
    ))
    return entries


@lru_cache(maxsize=12)
def _load(model_id, task_id, path, config_hash):
    if task_id == FAZ_TASK:
        module = "models.member_a_faz"
    else:
        base = VARIANTS[model_id][1]
        module = "models.member_a_v3" if base == "member_a_v3" else f"models.{base}.adapter"
    return importlib.import_module(module).load_model(task_id=task_id, device="cpu", config_path=path)


def infer_variant(payload):
    requested, task = payload["model"], payload["task"]
    model = resolve_model(requested, task)
    path, config_hash = variant_settings(model, task)
    if payload.get("boxes"):
        raise ValueError("传统算法不接受框提示")
    image = decode(payload["image"])
    gt = decode(payload["gt"], is_mask=True) if payload.get("gt") else None
    if gt is not None:
        validate_mask(gt, image.shape[:2])
    predictor = _load(model, task, path, config_hash)
    start = time.perf_counter()
    mask = predictor.predict(image)
    elapsed_ms = (time.perf_counter() - start) * 1000
    validate_mask(mask, image.shape[:2])
    name = FAZ_NAMES[model] if task == FAZ_TASK else VARIANTS[model][0]
    if requested == FINAL_MODEL_ID:
        name = FINAL_MODEL_NAME + (" · 超声门控" if task == "ultrasound" else "")
    return dict(task_id=task, model_id=requested, implementation_model_id=model, model_name=name,
                mask_png=png_uri(mask * 255), gt_png=png_uri(gt * 255) if gt is not None else None,
                metrics=evaluate(mask, gt) if gt is not None else None,
                config_sha256=config_hash, checkpoint_sha256=None,
                prompt_source="none", boxes=[], inference_ms=elapsed_ms, device="cpu", mock=False)


def faz_benchmark_rows():
    import csv

    path = ROOT / "results/member_a/faz_official/benchmark_summary.csv"
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for subset in ("all", "gt_positive"):
            for metric in ("dice", "iou", "precision", "recall", "hd95"):
                key = f"{subset}_{metric}"
                row[key] = float(row[key]) if row[key] else None
        row["evidence_source"] = "local_full_test"
    return rows
