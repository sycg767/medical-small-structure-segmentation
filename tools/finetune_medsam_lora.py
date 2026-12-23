"""Fit MedSAM image encoder LoRA + mask decoder on the member C frozen tasks."""

import argparse
import json
import math
import platform
import random
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version

import numpy as np
import torch
import torch.nn.functional as F

from models.medsam.adapter import load_model, scale_boxes
from models.medsam.lora import enable_joint, merge_joint
from shared.dataset import load_sample, read_manifest, release_pins, sha256
from shared.paths import ROOT, data_root, task_root, weight_path
from tools.finetune_medsam import git_head_sha, predict_union_logits, seed_everything, soft_dice_loss
from tools.medsam_joint_inputs import image_prompts, save_json

# Epochs count full passes over the prompted training subset, never over validation.
PLANS = {
    "chase_db1": (12, 7, 16, 2, 6e-4, 5e-5),
    "duke_dme": (13, 10, 12, 2, 5e-4, 7e-5),
    "ultrasound": (14, 11, 1, 1, 2e-4, 2e-5),
}
DEVICE = "cuda:0"
SOURCES = ("tools/finetune_medsam_lora.py", "tools/medsam_joint_inputs.py", "models/medsam/lora.py",
           "tools/finetune_medsam.py", "models/medsam/adapter.py", "models/medsam/automatic_prompts.py",
           "models/medsam/learned_prompts.py", "tools/calibrate_medsam_heat_gate.py",
           "shared/dataset.py", "shared/metrics.py", "shared/aggregate.py")


def output_path(task):
    return ROOT / "experiments" / f"C_medsam_{task}_joint_lora_001"


def atomic_torch(path, obj):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def recipe(task):
    number, parent, epochs, interval, lr, decoder_lr = PLANS[task]
    base = ROOT / f"results/member_c/C-EXP-{parent:03d}/config.json"
    cfg = json.loads(base.read_bytes())
    if cfg["task_id"] != task or sha256(weight_path(cfg["checkpoint_path"])) != cfg["checkpoint_sha256"]:
        raise ValueError("Invalid initialization checkpoint")
    return dict(task_id=task, experiment_id=f"C-EXP-{number:03d}", parent=base.parent.name,
                parent_config_sha256=sha256(base), initial_checkpoint_sha256=cfg["checkpoint_sha256"],
                epochs=epochs, validation_interval=interval, seed=42, depth=2, rank=8, alpha=16,
                lr=lr, decoder_lr=decoder_lr, weight_decay=0.01, batch_size=1, gradient_clip=1.,
                schedule="5% warmup then cosine to 10%", threshold=0.5,
                trainable="ViT-B blocks 10 and 11 (zero-based) Q,V LoRA plus mask decoder",
                loss="0.3 BCE + 0.7 soft Dice on foreground, BCE on negatives, 512px",
                augment="horizontal mirror alternating by epoch on CHASE and Duke, none on ultrasound",
                train_val="torch bicubic 1024, clamp and uint8 truncate, minmax, BF16 AMP, frozen prefix BF16",
                selection="max mean of all and positive patient Dice, ties by positive Dice; trained epochs only",
                sha256={p: sha256(ROOT / p) for p in SOURCES}, release_hashes=release_pins(task),
                code_commit_sha=git_head_sha(), torch_version=str(torch.__version__),
                python_version=platform.python_version(), gpu=torch.cuda.get_device_name(0),
                packages={p: version(p) for p in ("numpy", "Pillow", "segment-anything", "scipy", "scikit-image")})


def check_pair(root, row, hashes):
    for key in ("image_path", "mask_path"):
        if sha256(root / row[key]) != hashes[row[key]]:
            raise ValueError("Sample digest changed")
    return load_sample(root, row)


@torch.no_grad()
def prefix(encoder, image, depth):
    # Only the frozen part may be reused. Caching the final embedding would bypass LoRA.
    x = torch.from_numpy(np.ascontiguousarray(image)).to(DEVICE).permute(2, 0, 1)[None].float()
    x = F.interpolate(x, size=(1024, 1024), mode="bicubic", align_corners=False)
    x = x.clamp_(0, 255).trunc_()
    x = (x - x.amin()) / (x.amax() - x.amin()).clamp_min(1e-8)
    x = encoder.patch_embed(x) + encoder.pos_embed
    for block in encoder.blocks[:-depth]:
        x = block(x)
    return x.bfloat16()


def forward(sam, x, depth, boxes, shape, train):
    encoder = sam.image_encoder
    x = x.float()
    for block in encoder.blocks[-depth:]:
        x = block(x)
    embedding = encoder.neck(x.permute(0, 3, 1, 2))
    return predict_union_logits(sam, embedding, scale_boxes(boxes, shape),
                                (512, 512) if train else shape, DEVICE).float()


def step_data(sam, item, plan, training, mirror, cache):
    image, mask, boxes, index = item
    if mirror:
        image, mask = image[:, ::-1], mask[:, ::-1]
        w = image.shape[1]
        boxes = tuple((w-x1, y0, w-x0, y1) for x0, y0, x1, y1 in boxes)
    key = (training, index, mirror)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if key in cache:
            x = cache[key].to(DEVICE)
        else:
            x = prefix(sam.image_encoder, image, plan["depth"])
            if plan["task_id"] != "ultrasound":
                cache[key] = x.cpu()
        logits = forward(sam, x, plan["depth"], boxes, mask.shape, training)
    gt = torch.from_numpy(np.ascontiguousarray(mask)).to(DEVICE).float()[None, None]
    if not training:
        pred = logits > 0
        return int((pred * gt).sum()), int(pred.sum()), int(gt.sum())
    target = F.interpolate(gt, size=logits.shape[-2:], mode="nearest")
    bce = F.binary_cross_entropy_with_logits(logits, target)
    return 0.3 * bce + 0.7 * soft_dice_loss(logits, target) if mask.any() else bce


def validation_score(counts):
    # The project metric averages per image inside each patient, including both-empty = 1.
    scores = {}
    for positive in (False, True):
        groups = {}
        for pid, intersection, predicted, truth in counts:
            if positive and not truth:
                continue
            total = predicted + truth
            groups.setdefault(pid, []).append(2 * intersection / total if total else 1.)
        scores["positive" if positive else "all"] = float(np.mean([np.mean(g) for g in groups.values()]))
    return scores


@torch.no_grad()
def validate(sam, val, prompts, root, hashes, plan, cache):
    sam.eval()
    counts = []
    for i, row in enumerate(val):
        im, gt = check_pair(root, row, hashes)
        boxes = prompts[row["sample_id"]].boxes
        cnt = step_data(sam, (im, gt, boxes, i), plan, False, False, cache) if boxes else (0, 0, int(gt.sum()))
        counts.append((row["patient_id"], *cnt))
        if (i + 1) % 200 == 0:
            print(f"val {i+1}/{len(val)}", flush=True)
    return validation_score(counts)


def fit(task):
    torch.set_num_threads(4)
    plan = recipe(task)
    seed_everything(plan["seed"])
    folder = output_path(task)
    folder.mkdir(exist_ok=True)
    plan_path = folder / "recipe.json"
    if plan_path.exists() and json.loads(plan_path.read_bytes()) != plan:
        raise ValueError("Training inputs changed. Use a new run.")
    save_json(plan_path, plan)
    if (folder / "trained.json").exists():
        print(task, "already trained")
        return
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    root = task_root(data_root(), task)
    rows, hashes, proof = read_manifest(root, task, pins=plan["release_hashes"])
    train, val = ([r for r in rows if r["split"] == split] for split in ("train", "val"))
    base = ROOT / "results/member_c" / plan["parent"] / "config.json"
    strategy = json.loads(base.read_bytes())["prompt_strategy"]
    print(f"{task} {plan['experiment_id']} preparing {len(train)} train and {len(val)} val", flush=True)
    prompts = image_prompts(root, train, hashes, strategy)
    prompts.update(image_prompts(root, val, hashes, strategy))
    save_json(folder / "prompts.json", {k: v.boxes for k, v in prompts.items()})
    active = [r for r in train if prompts[r["sample_id"]].boxes]
    n = len(active)
    stats = dict(train=len(train), train_prompted=n, val=len(val),
                 train_prompted_negative=sum(r["has_foreground"] == "0" for r in active),
                 val_prompted=sum(bool(prompts[r["sample_id"]].boxes) for r in val))
    sam = load_model(task_id=task, device=DEVICE, config_path=base).model
    lora = enable_joint(sam, plan["depth"], plan["rank"], plan["alpha"])
    decoder = list(sam.mask_decoder.parameters())
    stats.update(lora_params=sum(p.numel() for p in lora), decoder_params=sum(p.numel() for p in decoder))
    print(task, stats, flush=True)
    optimizer = torch.optim.AdamW([dict(params=lora, lr=plan["lr"]),
                                   dict(params=decoder, lr=plan["decoder_lr"])],
                                  weight_decay=plan["weight_decay"])
    steps = plan["epochs"] * n
    warmup = max(1, round(steps * 0.05))

    def factor(i):
        if i < warmup:
            return (i + 1) / warmup
        return .55 + .45 * math.cos(math.pi * (i-warmup) / (steps-warmup))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
    learnable = {k: v for k, v in sam.named_parameters() if v.requires_grad}
    state_path = folder / "resume.pt"
    history, cache = [], {}
    best, offset, elapsed, loss_sum = None, 0, 0., 0.
    if state_path.exists():
        saved = torch.load(state_path, map_location="cpu", weights_only=True)
        if saved["recipe"] != sha256(plan_path) or saved["prompts"] != sha256(folder / "prompts.json"):
            raise ValueError("Resume mismatch")
        sam.load_state_dict(saved["weights"], strict=False)
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        best, history, offset = saved["best"], saved["history"], saved["step"]
        elapsed, loss_sum = saved["elapsed"], saved["loss_sum"]
        del saved
        print("resumed from", offset, flush=True)

    def snapshot(step):
        atomic_torch(state_path, dict(recipe=sha256(plan_path), prompts=sha256(folder / "prompts.json"),
                     weights=learnable, optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                     history=history, best=best, step=step, elapsed=elapsed+time.monotonic()-start,
                     loss_sum=loss_sum))

    for ep in range(offset // n, plan["epochs"]):
        sam.mask_decoder.train()
        order = list(range(n))
        random.Random(plan["seed"] + ep).shuffle(order)
        for j in range(offset % n if ep == offset // n else 0, n):
            idx = order[j]
            row = active[idx]
            img, mask = check_pair(root, row, hashes)
            item = img, mask, prompts[row["sample_id"]].boxes, idx
            optimizer.zero_grad(set_to_none=True)
            loss = step_data(sam, item, plan, True, bool(ep % 2), cache)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora + decoder, 1., error_if_nonfinite=True)
            step = ep * n + j + 1
            if step == 1:
                for group in [lora, decoder]:
                    if not any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in group):
                        raise RuntimeError("Missing joint gradient")
                print("Gradient check OK: LoRA and decoder", flush=True)
            optimizer.step()
            scheduler.step()
            loss_sum += loss.item()
            if step % 100 == 0 or step == 1:
                print(f"{task} {step}/{steps} loss={loss_sum/(j+1):.5f} "
                      f"elapsed={time.monotonic()-start:.1f}s peak={torch.cuda.max_memory_allocated()/2**20:.0f}MiB",
                      flush=True)
                if j+1 < n:
                    snapshot(step)
        entry = dict(epoch=ep+1, mean_loss=loss_sum/n)
        loss_sum = 0.
        if (ep+1) % plan["validation_interval"] == 0 or ep+1 == plan["epochs"]:
            scores = validate(sam, val, prompts, root, hashes, plan, cache)
            entry["validation_dice"] = scores
            key = ((scores["all"] + scores["positive"]) / 2, scores["positive"])
            if best is None or key > best["key"]:
                best = dict(epoch=ep+1, key=key, scores=scores)
                atomic_torch(folder / "best.pt", learnable)
        print(task, entry, flush=True)
        history.append(entry)
        save_json(folder / "history.json", history)
        snapshot((ep+1) * n)
    sam.load_state_dict(torch.load(folder / "best.pt", map_location="cpu", weights_only=True), strict=False)
    for block in sam.image_encoder.blocks[-plan["depth"]:]:
        if not all(layer.weight.abs().sum().item() > 0 for layer in (block.attn.qkv.q, block.attn.qkv.v)):
            raise ValueError("Empty LoRA update")
    del optimizer, scheduler, cache
    sam = merge_joint(sam.cpu())
    relative = f"checkpoints/medsam/finetuned/medsam_{task}_joint_lora_001.pth"
    target = weight_path(relative)
    target.parent.mkdir(exist_ok=True, parents=True)
    if target.exists():
        raise FileExistsError(target)
    atomic_torch(target, sam.state_dict())
    save_json(folder / "trained.json", dict(**stats, best=best, checkpoint_path=relative,
              checkpoint_sha256=sha256(target), recipe_sha256=sha256(plan_path), dataset_version=proof["dataset_version"],
              best_sha256=sha256(folder / "best.pt"), train_time_s=elapsed+time.monotonic()-start,
              train_peak_bytes=torch.cuda.max_memory_allocated(), command=[sys.executable, *sys.argv],
              ended_at=datetime.now(timezone.utc).isoformat()))
    print("TRAINED", task, best, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--task", required=True, choices=[*PLANS, "all"])
    args = cli.parse_args()
    for task_id in (PLANS if args.task == "all" else [args.task]):
        fit(task_id)
        torch.cuda.empty_cache()
