"""Local coursework segmentation application using the team's adapters."""

import argparse
import base64
import binascii
import csv
import importlib.util
import io
import json
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
from PIL import Image, UnidentifiedImageError

from shared.contracts import MODEL_IDS, Prompt, validate_image, validate_mask, validate_prompt
from shared.dataset import load_sample, read_samples
from shared.metrics import evaluate
from shared.paths import ROOT, data_root, task_root
from shared.registry import load, settings

TASKS = {"chase_db1": "CHASE_DB1 · 眼底血管", "duke_dme": "Duke DME · 视网膜积液", "ultrasound": "Ultrasound · 臂丛神经"}
NAMES = dict(otsu="Otsu", adaptive_threshold="Adaptive Threshold", unet="U-Net", swin_unet="Swin-Unet", medsam="MedSAM", mock="开发 Mock")
STATIC = {"/": ("index.html", "text/html; charset=utf-8"), "/app.js": ("app.js", "text/javascript; charset=utf-8")}


def registry(device, allow_mock):
    result = {}
    for task in TASKS:
        result[task] = []
        for model in MODEL_IDS:
            reason = ""
            try:
                settings(model, task)
                if model == "medsam" and importlib.util.find_spec("segment_anything") is None:
                    reason = "缺少 MedSAM 的 Segment Anything 依赖"
            except (OSError, KeyError, ValueError, TypeError) as error:
                reason = str(error)
            result[task].append(dict(id=model, title=NAMES[model], available=not reason, reason=reason))
        if allow_mock:
            result[task].append(dict(id="mock", title=NAMES["mock"], available=True, reason="模拟输出"))
    return dict(tasks=TASKS, models=result, device=device, mock_enabled=allow_mock)


def benchmarks():
    path = ROOT / "results" / "benchmark_summary.csv"
    if not path.is_file():
        return {"rows": []}
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    return {"rows": rows}


def list_local_samples(task, limit=18):
    if task not in TASKS:
        raise ValueError("不支持该任务")
    try:
        dataset = task_root(data_root(), task)
        if not (dataset / "splits.csv").is_file():
            return {"available": False, "samples": []}
        rows = read_samples(dataset, "test")
    except (OSError, ValueError):
        return {"available": False, "samples": []}
    positives = [r for r in rows if r.get("has_foreground") == "1"]
    negatives = [r for r in rows if r.get("has_foreground") != "1"]
    chosen = positives[: max(1, limit - 4)] + negatives[:4]
    if len(chosen) < limit:
        seen = {r["sample_id"] for r in chosen}
        for r in rows:
            if r["sample_id"] not in seen:
                chosen.append(r)
                seen.add(r["sample_id"])
            if len(chosen) >= limit:
                break
    return {
        "available": True,
        "total_test": len(rows),
        "samples": [
            dict(
                sample_id=r["sample_id"],
                patient_id=r["patient_id"],
                has_foreground=r.get("has_foreground") == "1",
                width=int(r["width"]),
                height=int(r["height"]),
            )
            for r in chosen
        ],
    }


def load_local_sample(task, sample_id):
    if task not in TASKS:
        raise ValueError("不支持该任务")
    dataset = task_root(data_root(), task)
    rows = read_samples(dataset, "test")
    match = next((r for r in rows if r["sample_id"] == sample_id), None)
    if match is None:
        raise ValueError(f"未在冻结测试集中找到样本：{sample_id}")
    image, mask = load_sample(dataset, match)
    image_uri = png_uri(image)
    gt_uri = png_uri((mask * 255).astype(np.uint8))
    return dict(
        sample_id=sample_id,
        patient_id=match["patient_id"],
        has_foreground=match.get("has_foreground") == "1",
        width=int(image.shape[1]),
        height=int(image.shape[0]),
        image_png=image_uri,
        image_b64=image_uri.split(",", 1)[1],
        gt_png=gt_uri,
        gt_b64=gt_uri.split(",", 1)[1],
    )


def auto_prompt(task, encoded_image):
    if task not in TASKS:
        raise ValueError("不支持该任务")
    config_path = ROOT / "configs" / f"medsam_{task}_auto_v1.json"
    if not config_path.is_file():
        raise ValueError("未找到该任务的 MedSAM 自动提示配置")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    strategy = config.get("prompt_strategy")
    if not strategy:
        raise ValueError("自动提示配置缺少 prompt_strategy")
    from models.medsam.automatic_prompts import candidate_prompt

    image = decode(encoded_image)
    if "relative_box" in strategy and "region" not in strategy:
        validate_image(image)
        h, w = image.shape[:2]
        if int(image.max()) - int(image.min()) < strategy.get("min_dynamic_range", 8):
            prompt = Prompt((), "auto")
        else:
            x0, y0, x1, y1 = strategy["relative_box"]
            box = (
                max(0, int(round(x0 * w))),
                max(0, int(round(y0 * h))),
                min(w, int(round(x1 * w))),
                min(h, int(round(y1 * h))),
            )
            prompt = Prompt((box,), "auto")
            validate_prompt(prompt, (h, w))
    else:
        prompt = candidate_prompt(image, strategy)
    return dict(
        boxes=[list(box) for box in prompt.boxes],
        strategy_id=strategy.get("strategy_id", "auto"),
        source="auto",
    )


def decode(encoded, *, is_mask=False):
    try:
        source = base64.b64decode(encoded, validate=True)
        with Image.open(io.BytesIO(source)) as im:
            if im.format not in {"PNG", "JPEG", "TIFF"} or getattr(im, "n_frames", 1) != 1:
                raise ValueError("请选择单帧 PNG、JPEG 或 TIFF 图像")
            if im.width * im.height > 16_000_000:
                raise ValueError("图像超过 1600 万像素")
            if is_mask:
                if im.mode not in {"1", "L"}:
                    raise ValueError("GT 必须是单通道二值图像")
                pixels = np.asarray(im.convert("L"))
                if not np.isin(pixels, (0, 1, 255)).all():
                    raise ValueError("GT 像素只能为 0、1 或 255")
                return (pixels != 0).astype(np.uint8)
            if im.mode not in {"L", "RGB"}:
                raise ValueError("原图必须是 8 位灰度或 RGB 图像")
            return np.asarray(im.convert("RGB"))
    except (UnidentifiedImageError, binascii.Error, Image.DecompressionBombError, TypeError) as error:
        raise ValueError("无法读取上传文件") from error


def png_uri(pixels):
    stream = io.BytesIO()
    Image.fromarray(pixels).save(stream, format="PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


def infer(payload, device, allow_mock):
    task, model = payload["task"], payload["model"]
    if task not in TASKS or (model not in MODEL_IDS and (model != "mock" or not allow_mock)):
        raise ValueError("不支持该任务或模型")
    # CPU-only classical adapters remain usable alongside CUDA neural models.
    if model in {"otsu", "adaptive_threshold"}:
        device = "cpu"
    image = decode(payload["image"])
    validate_image(image)
    gt = decode(payload["gt"], is_mask=True) if payload.get("gt") else None
    if gt is not None:
        if gt.shape != image.shape[:2]:
            raise ValueError("真实标注的尺寸与原图不一致")
        validate_mask(gt, image.shape[:2])
    boxes = tuple(tuple(box) for box in payload.get("boxes", ()))
    prompt = None
    if model == "medsam":
        prompt_source = payload.get("prompt_source", "manual")
        if prompt_source not in {"manual", "auto"}:
            prompt_source = "manual"
        prompt = Prompt(boxes, prompt_source)
        validate_prompt(prompt, image.shape[:2])
    elif boxes:
        raise ValueError("所选模型不接受框提示")

    config_hash = weight_hash = None
    if model == "mock":
        start = time.perf_counter()
        prediction = np.zeros(image.shape[:2], dtype=np.uint8)
        height, width = prediction.shape
        prediction[height // 4: max(height // 4 + 1, height * 3 // 4), width // 4: max(width // 4 + 1, width * 3 // 4)] = 1
        elapsed_ms = (time.perf_counter() - start) * 1000
    else:
        path, weight_path, weight_hash, config_hash = settings(model, task)
        stat = weight_path.stat() if weight_path else None
        signature = (stat.st_size, stat.st_mtime_ns) if stat else None
        predictor = load(model, task, device, path, weight_path, config_hash, signature, weight_hash)
        if device.startswith("cuda"):
            import torch
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        prediction = predictor.predict(image, prompt=prompt)
        if device.startswith("cuda"):
            import torch
            torch.cuda.synchronize(device)
        elapsed_ms = (time.perf_counter() - start) * 1000
    validate_mask(prediction, image.shape[:2])
    return dict(mask_png=png_uri(prediction * 255), gt_png=png_uri(gt * 255) if gt is not None else None,
                metrics=evaluate(prediction, gt) if gt is not None else None,
                task_id=task, model_id=model, config_sha256=config_hash, checkpoint_sha256=weight_hash,
                prompt_source=prompt.source if prompt else "none", boxes=boxes, inference_ms=elapsed_ms,
                device=device if model != "mock" else None, mock=model == "mock")


class Handler(BaseHTTPRequestHandler):
    def respond(self, status, content, mime):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(content)

    def json_response(self, status, payload):
        self.respond(status, json.dumps(payload, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self):
        parsed = urlparse(self.path)
        route = parsed.path
        if route == "/registry":
            self.json_response(200, registry(self.server.device, self.server.allow_mock))
        elif route == "/benchmarks":
            self.json_response(200, benchmarks())
        elif route == "/samples":
            params = parse_qs(parsed.query)
            task = params.get("task", [""])[0]
            try:
                self.json_response(200, list_local_samples(task))
            except ValueError as error:
                self.json_response(400, {"error": str(error)})
        elif route in STATIC:
            filename, mime = STATIC[route]
            self.respond(200, Path(__file__).with_name(filename).read_bytes(), mime)
        else:
            self.json_response(404, {"error": "页面不存在"})

    def do_POST(self):
        port = self.server.server_port
        allowed = {f"127.0.0.1:{port}", f"localhost:{port}"}
        origin = self.headers.get("Origin")
        if self.headers.get("Host") not in allowed or (origin and origin not in {f"http://{host}" for host in allowed}):
            self.json_response(403, {"error": "只接受本机页面发起的请求"})
            return
        if self.path not in {"/preview", "/infer", "/sample-load", "/auto-prompt"}:
            self.json_response(404, {"error": "接口不存在"})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 48 * 1024 * 1024 or self.headers.get_content_type() != "application/json":
                raise ValueError("上传内容为空、太大或格式错误")
            payload = json.loads(self.rfile.read(size))
            if self.path == "/preview":
                pixels = decode(payload["image"])
                result = dict(image_png=png_uri(pixels), height=pixels.shape[0], width=pixels.shape[1])
            elif self.path == "/sample-load":
                result = load_local_sample(payload["task"], payload["sample_id"])
            elif self.path == "/auto-prompt":
                result = auto_prompt(payload["task"], payload["image"])
            else:
                result = infer(payload, self.server.device, self.server.allow_mock)
        except (OSError, ValueError, TypeError, KeyError, RuntimeError, ImportError) as error:
            self.json_response(400, {"error": str(error)})
        else:
            self.json_response(200, result)


def serve(device, allow_mock, port):
    server = HTTPServer(("127.0.0.1", port), Handler)
    server.device, server.allow_mock = device, allow_mock
    print(f"http://127.0.0.1:{server.server_port}  device={device}  mock={allow_mock}", flush=True)
    with server:
        server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--allow-mock", action="store_true")
    args = parser.parse_args()
    serve(args.device, args.allow_mock, args.port)
