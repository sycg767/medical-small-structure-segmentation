"""Fine-tune MedSAM Mask Decoder (frozen ViT-B encoder, native BF16 on Ampere+) for small-structure tasks."""

import argparse
import copy
import csv
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from segment_anything import sam_model_registry
from skimage.transform import resize

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.medsam.adapter import load_model, scale_boxes
from models.medsam.automatic_prompts import candidate_prompt
from shared.aggregate import summarize
from shared.contracts import Prompt, SPEC_VERSION, validate_prompt
from shared.dataset import load_sample, read_samples, release_pins, sha256, verify
from shared.metrics import evaluate
from shared.paths import ROOT, data_root, task_root, weight_path

EXP_IDS = {"chase_db1": "C-EXP-007", "duke_dme": "C-EXP-008", "ultrasound": "C-EXP-009"}


def auto_prompt_for_image(image: np.ndarray, strategy: dict) -> Prompt:
    if "relative_box" in strategy and "region" not in strategy:
        h, w = image.shape[:2]
        if int(image.max()) - int(image.min()) < strategy.get("min_dynamic_range", 8):
            return Prompt((), "auto")
        x0, y0, x1, y1 = strategy["relative_box"]
        box = (
            max(0, int(round(x0 * w))),
            max(0, int(round(y0 * h))),
            min(w, int(round(x1 * w))),
            min(h, int(round(y1 * h))),
        )
        prompt = Prompt((box,), "auto")
        validate_prompt(prompt, (h, w))
        return prompt
    return candidate_prompt(image, strategy)


def stratified_subset(rows: list[dict], max_per_patient_per_class: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    by_patient: dict[str, dict[str, list[dict]]] = {}
    for r in rows:
        bucket = by_patient.setdefault(r["patient_id"], {"pos": [], "neg": []})
        bucket["pos" if r.get("has_foreground") == "1" else "neg"].append(r)
    chosen = []
    for pid in sorted(by_patient):
        for cls in ("pos", "neg"):
            items = list(by_patient[pid][cls])
            rng.shuffle(items)
            chosen.extend(items[:max_per_patient_per_class])
    return chosen


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def preprocess_image(image: np.ndarray) -> torch.Tensor:
    resized = resize(image, (1024, 1024), order=3, preserve_range=True, anti_aliasing=True).astype(np.uint8)
    low, high = float(resized.min()), float(resized.max())
    normalized = (resized.astype(np.float32) - low) / max(high - low, 1e-8)
    return torch.from_numpy(normalized).permute(2, 0, 1).unsqueeze(0)


def soft_dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    inter = (probs * target).sum(dim=(1, 2, 3))
    denom = probs.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    return (1.0 - (2.0 * inter + eps) / (denom + eps)).mean()


def git_head_sha() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def encode_split(sam, dataset: Path, rows: list[dict], strategy: dict, device: str, augment: bool) -> list[dict]:
    items = []
    sam.image_encoder.eval()
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
        for row in rows:
            img, gt = load_sample(dataset, row)
            variants = [(img, gt)]
            if augment:
                variants.append((np.ascontiguousarray(img[:, ::-1, :]), np.ascontiguousarray(gt[:, ::-1])))
                if strategy.get("region") == "retinal_field":
                    variants.append((np.ascontiguousarray(img[::-1, :, :]), np.ascontiguousarray(gt[::-1, :])))
                    variants.append((np.ascontiguousarray(img[::-1, ::-1, :]), np.ascontiguousarray(gt[::-1, ::-1])))
            for v_img, v_gt in variants:
                prompt = auto_prompt_for_image(v_img, strategy)
                if not prompt.boxes:
                    continue
                tensor = preprocess_image(v_img).to(device)
                emb = sam.image_encoder(tensor).to(torch.bfloat16).cpu()
                boxes_1024 = scale_boxes(prompt.boxes, v_img.shape[:2])
                items.append({
                    "sample_id": row["sample_id"],
                    "patient_id": row["patient_id"],
                    "shape": v_img.shape[:2],
                    "embedding": emb,
                    "boxes_1024": boxes_1024,
                    "gt": v_gt,
                    "has_fg": int(v_gt.sum() > 0),
                })
    return items


def predict_union_logits(sam, embedding: torch.Tensor, boxes_1024: np.ndarray, out_size: tuple[int, int], device: str, jitter: float = 0.0) -> torch.Tensor:
    boxes = boxes_1024.copy()
    if jitter > 0.0:
        for i in range(len(boxes)):
            w = boxes[i, 2] - boxes[i, 0]
            h = boxes[i, 3] - boxes[i, 1]
            dx0 = random.uniform(-jitter, jitter) * w
            dy0 = random.uniform(-jitter, jitter) * h
            dx1 = random.uniform(-jitter, jitter) * w
            dy1 = random.uniform(-jitter, jitter) * h
            boxes[i, 0] = np.clip(boxes[i, 0] + dx0, 0, 1020)
            boxes[i, 1] = np.clip(boxes[i, 1] + dy0, 0, 1020)
            boxes[i, 2] = np.clip(boxes[i, 2] + dx1, boxes[i, 0] + 4, 1024)
            boxes[i, 3] = np.clip(boxes[i, 3] + dy1, boxes[i, 1] + 4, 1024)

    boxes_t = torch.as_tensor(boxes, dtype=torch.float32, device=device)
    pe = sam.prompt_encoder.get_dense_pe()
    logits_list = []
    for box in boxes_t:
        with torch.no_grad():
            sparse, dense = sam.prompt_encoder(points=None, boxes=box.view(1, 1, 4), masks=None)
        low_res, _ = sam.mask_decoder(
            image_embeddings=embedding,
            image_pe=pe,
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense,
            multimask_output=False,
        )
        logits_list.append(F.interpolate(low_res, size=out_size, mode="bilinear", align_corners=False))
    return torch.amax(torch.stack(logits_list, dim=0), dim=0)


def eval_val(sam, val_items: list[dict], device: str) -> tuple[float, float]:
    sam.mask_decoder.eval()
    records = []
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
        for item in val_items:
            emb = item["embedding"].to(device)
            union_logits = predict_union_logits(sam, emb, item["boxes_1024"], item["shape"], device, jitter=0.0)
            pred = (union_logits.sigmoid()[0, 0] > 0.5).cpu().numpy().astype(np.uint8)
            m = evaluate(pred, item["gt"])
            records.append(dict(sample_id=item["sample_id"], patient_id=item["patient_id"], status="ok", **m))
    summary = summarize(records, expected_sample_ids={r["sample_id"] for r in records})
    return (
        summary["gt_positive"]["metrics"]["dice"]["patient_macro"],
        summary["all"]["metrics"]["dice"]["patient_macro"],
    )


def finetune_task(task_id: str, device: str, epochs: int, lr: float, seed: int) -> dict:
    seed_everything(seed)
    exp_id = EXP_IDS[task_id]
    run_id = f"C_medsam_{task_id}_decoder_ft_001"
    dataset = task_root(data_root(), task_id)
    release = verify(dataset, task_id, pins=release_pins(task_id))

    auto_cfg_path = ROOT / "configs" / f"medsam_{task_id}_auto_v1.json"
    base_cfg = json.loads(auto_cfg_path.read_text(encoding="utf-8"))
    strategy = base_cfg["prompt_strategy"]
    base_ckpt = weight_path(base_cfg["checkpoint_path"])

    print(f"\n=== Fine-tuning MedSAM Mask Decoder on {task_id} ({exp_id}) ===", flush=True)
    sam = sam_model_registry["vit_b"](checkpoint=str(base_ckpt)).to(device)
    for p in sam.image_encoder.parameters():
        p.requires_grad = False
    for p in sam.prompt_encoder.parameters():
        p.requires_grad = False
    for p in sam.mask_decoder.parameters():
        p.requires_grad = True

    train_rows = read_samples(dataset, "train")
    val_rows = read_samples(dataset, "val")
    test_rows = read_samples(dataset, "test")

    do_augment = True
    if task_id == "ultrasound":
        train_rows = stratified_subset(train_rows, max_per_patient_per_class=10, seed=seed)
        val_rows = stratified_subset(val_rows, max_per_patient_per_class=8, seed=seed)
        do_augment = False

    t0 = time.perf_counter()
    print(f"[{task_id}] Pre-computing frozen ViT-B embeddings (train={len(train_rows)}, val={len(val_rows)})...", flush=True)
    train_items = encode_split(sam, dataset, train_rows, strategy, device, augment=do_augment)
    val_items = encode_split(sam, dataset, val_rows, strategy, device, augment=False)
    print(f"[{task_id}] Cached {len(train_items)} train + {len(val_items)} val embeddings in {time.perf_counter() - t0:.1f}s", flush=True)

    # Free encoder VRAM during decoder training
    sam.image_encoder.cpu()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    base_val_pos, base_val_all = eval_val(sam, val_items, device)
    print(f"[{task_id}] Epoch 0 (zero-shot): val_gt_pos_dice={base_val_pos:.4f}  val_all_dice={base_val_all:.4f}", flush=True)

    optimizer = torch.optim.AdamW(sam.mask_decoder.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)

    best_score = (base_val_all, base_val_pos) if task_id == "ultrasound" else (base_val_pos, base_val_all)
    best_decoder = copy.deepcopy(sam.mask_decoder.state_dict())
    best_epoch = 0
    history = [{"epoch": 0, "train_loss": None, "val_gt_positive_dice": base_val_pos, "val_all_dice": base_val_all}]

    train_size = (512, 512)
    for ep in range(1, epochs + 1):
        sam.mask_decoder.train()
        random.shuffle(train_items)
        ep_losses = []
        for item in train_items:
            emb = item["embedding"].to(device)
            gt_t = torch.from_numpy(item["gt"].astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device)
            gt_512 = F.interpolate(gt_t, size=train_size, mode="nearest")

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
                logits = predict_union_logits(sam, emb, item["boxes_1024"], train_size, device, jitter=0.03)
                bce = F.binary_cross_entropy_with_logits(logits, gt_512)
                if item["has_fg"]:
                    loss = 0.5 * bce + 0.5 * soft_dice_loss(logits, gt_512)
                else:
                    loss = bce
            loss.backward()
            torch.nn.utils.clip_grad_norm_(sam.mask_decoder.parameters(), 1.0)
            optimizer.step()
            ep_losses.append(float(loss.item()))
        scheduler.step()

        mean_loss = float(np.mean(ep_losses))
        if ep % 5 == 0 or ep == epochs:
            val_pos, val_all = eval_val(sam, val_items, device)
            history.append({"epoch": ep, "train_loss": mean_loss, "val_gt_positive_dice": val_pos, "val_all_dice": val_all})
            print(f"[{task_id}] Epoch {ep:02d}/{epochs}: loss={mean_loss:.4f}  val_gt_pos_dice={val_pos:.4f}  val_all_dice={val_all:.4f}", flush=True)
            if (val_all, val_pos) > best_score if task_id == "ultrasound" else (val_pos, val_all) > best_score:
                best_score = (val_all, val_pos) if task_id == "ultrasound" else (val_pos, val_all)
                best_decoder = copy.deepcopy(sam.mask_decoder.state_dict())
                best_epoch = ep

    # Save full fine-tuned MedSAM checkpoint (compatible with models/medsam/adapter.py!)
    sam.mask_decoder.load_state_dict(best_decoder)
    sam.image_encoder.to("cpu")
    sam.cpu()
    ckpt_rel = f"checkpoints/medsam/finetuned/medsam_{task_id}_decoder_ft_v1.pth"
    ckpt_out = ROOT / ckpt_rel
    ckpt_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(sam.state_dict(), ckpt_out)
    ckpt_sha = sha256(ckpt_out)
    print(f"[{task_id}] Saved best checkpoint (epoch {best_epoch}, val_gt_pos={best_score[0]:.4f}) -> {ckpt_rel} ({ckpt_sha[:12]})", flush=True)

    # Free training model and run official test evaluation through shared adapter!
    del sam
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    exp_dir = ROOT / "experiments" / run_id
    pred_dir = exp_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    pub_dir = ROOT / "results" / "member_c" / exp_id
    pub_dir.mkdir(parents=True, exist_ok=True)

    ft_cfg = copy.deepcopy(base_cfg)
    ft_cfg["checkpoint_path"] = ckpt_rel
    ft_cfg["checkpoint_sha256"] = ckpt_sha
    ft_cfg["source"] = f"Local Mask Decoder fine-tuning from MedSAM ViT-B ({base_cfg['checkpoint_sha256'][:12]})"
    ft_cfg["finetune"] = {
        "trainable": "mask_decoder",
        "frozen": ["image_encoder", "prompt_encoder"],
        "precision": "bfloat16",
        "loss": "0.5 * BCEWithLogitsLoss + 0.5 * SoftDiceLoss (union logits at 512x512)",
        "epochs": epochs,
        "best_epoch": best_epoch,
        "lr": lr,
        "seed": seed,
        "best_val_gt_positive_dice": best_score[0],
        "best_val_all_dice": best_score[1],
    }

    cfg_text = json.dumps(ft_cfg, indent=2, ensure_ascii=False) + "\n"
    (exp_dir / "config.json").write_text(cfg_text, encoding="utf-8")
    (pub_dir / "config.json").write_text(cfg_text, encoding="utf-8")
    (exp_dir / "train_history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    cfg_sha = sha256(pub_dir / "config.json")

    predictor = load_model(task_id=task_id, device=device, checkpoint_path=ckpt_out, config_path=pub_dir / "config.json")

    # Warmup
    w_img, _ = load_sample(dataset, test_rows[0])
    _ = predictor.predict(w_img, prompt=auto_prompt_for_image(w_img, strategy))
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    records = []
    infer_times = []
    prompt_times = []
    for idx, row in enumerate(test_rows, 1):
        img, gt = load_sample(dataset, row)
        tp0 = time.perf_counter()
        prompt = auto_prompt_for_image(img, strategy)
        validate_prompt(prompt, img.shape[:2])
        p_ms = (time.perf_counter() - tp0) * 1000

        if device.startswith("cuda"):
            torch.cuda.synchronize(device)
        ti0 = time.perf_counter()
        pred = predictor.predict(img, prompt=prompt)
        if device.startswith("cuda"):
            torch.cuda.synchronize(device)
        i_ms = (time.perf_counter() - ti0) * 1000

        Image.fromarray((pred * 255).astype(np.uint8), mode="L").save(pred_dir / f"{row['sample_id']}.png")
        m = evaluate(pred, gt)
        records.append(dict(sample_id=row["sample_id"], patient_id=row["patient_id"], status="ok", **m))
        prompt_times.append(p_ms)
        infer_times.append(i_ms)
        if idx % 100 == 0 or idx == len(test_rows):
            print(f"[{task_id} test] {idx}/{len(test_rows)}  last_dice={m['dice']:.4f}  infer_ms={i_ms:.1f}", flush=True)

    expected_ids = {r["sample_id"] for r in test_rows}
    summary = summarize(records, expected_sample_ids=expected_ids)
    summary.update({
        "task_id": task_id,
        "model_id": "medsam",
        "split": "test",
        "prompt_mode": "auto",
        "strategy_id": strategy["strategy_id"],
        "scope": "full split (fine-tuned mask decoder)",
        "dataset_version": release["dataset_version"],
        "splits_sha256": release["hashes"]["splits.csv"],
        "run_id": run_id,
        "status": "PASS",
        "mean_timing_ms": {
            "prompt_ms": float(np.mean(prompt_times)),
            "inference_ms": float(np.mean(infer_times)),
            "total_ms": float(np.mean(prompt_times) + np.mean(infer_times)),
        },
    })

    run_meta = {
        "spec_version": SPEC_VERSION,
        "run_id": run_id,
        "experiment_id": exp_id,
        "model_id": "medsam",
        "task_id": task_id,
        "split": "test",
        "dataset_version": release["dataset_version"],
        "splits_sha256": release["hashes"]["splits.csv"],
        "dataset_files_sha256": release["hashes"]["dataset_files.sha256"],
        "dataset_meta_sha256": release["hashes"]["dataset_meta.json"],
        "checkpoint_sha256": ckpt_sha,
        "config_sha256": cfg_sha,
        "device": device,
        "gpu": torch.cuda.get_device_name(0) if device.startswith("cuda") and torch.cuda.is_available() else None,
        "seed": seed,
        "prompt_mode": "auto",
        "expected_samples": len(test_rows),
        "completed_samples": len(records),
        "failed_samples": 0,
        "status": "PASS",
        "command": ["python", "-m", "tools.finetune_medsam", "--task", task_id, "--epochs", str(epochs), "--lr", str(lr), "--device", device],
        "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)) if device.startswith("cuda") else 0,
        "code_commit_sha": git_head_sha(),
    }

    with (exp_dir / "per_sample.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    summary_text = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    meta_text = json.dumps(run_meta, indent=2, allow_nan=False) + "\n"
    (exp_dir / "summary.json").write_text(summary_text, encoding="utf-8")
    (exp_dir / "run_meta.json").write_text(meta_text, encoding="utf-8")
    (pub_dir / "summary.json").write_text(summary_text, encoding="utf-8")
    (pub_dir / "run_meta.json").write_text(meta_text, encoding="utf-8")

    print(
        f"TEST DONE {exp_id} ({task_id} fine-tuned auto): "
        f"all_dice={summary['all']['metrics']['dice']['patient_macro']:.4f}  "
        f"gt_pos_dice={summary['gt_positive']['metrics']['dice']['patient_macro']:.4f}  "
        f"hd95={summary['gt_positive']['metrics']['hd95']['patient_macro']:.2f}",
        flush=True,
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("chase_db1", "duke_dme", "ultrasound", "both", "all"), default="both")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.task == "all":
        tasks = ("chase_db1", "duke_dme", "ultrasound")
    elif args.task == "both":
        tasks = ("chase_db1", "duke_dme")
    else:
        tasks = (args.task,)
    for tid in tasks:
        finetune_task(tid, args.device, args.epochs, args.lr, args.seed)


if __name__ == "__main__":
    main()
