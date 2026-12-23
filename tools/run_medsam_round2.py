"""Second-round joint LoRA training. All model selection is confined to validation."""

import argparse
import csv
import json
import math
import platform
import random
import subprocess
import sys
import time
import traceback
from collections import defaultdict
from datetime import datetime, timezone
from importlib.metadata import version
from statistics import mean, stdev

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from models.medsam.adapter import load_model, scale_boxes
from models.medsam.lora import enable_joint, merge_joint
from models.medsam.multiscale import combine, crop_geometry, probabilities, project_context
from models.medsam.multiscale import load_model as load_optimized
from scripts.evaluate import evaluate_directory
from shared.contracts import SPEC_VERSION, validate_mask
from shared.dataset import load_sample, read_manifest, release_pins, sha256
from shared.paths import ROOT, data_root, task_root, weight_path
from tools.evaluate_medsam_lora import patients, prefetch, register, write_table
from tools.finetune_medsam import git_head_sha, predict_union_logits, seed_everything, soft_dice_loss
from tools.finetune_medsam_lora import DEVICE, SOURCES, atomic_torch, check_pair, prefix, validation_score
from tools.medsam_joint_inputs import image_prompts, save_json
from tools.run_medsam_ultrasound import examples

# Baseline for comparison, initialization, epochs, validation cadence and peak learning rates.
PLANS = {
    "chase_db1": (15, 12, 12, 12, 3, 3e-4, 3e-5),
    "duke_dme": (16, 13, 13, 12, 2, 2e-4, 3e-5),
    "ultrasound": (17, 14, 11, 3, 1, 7e-5, 7e-6),
}
FILES = (*SOURCES, "tools/run_medsam_round2.py", "models/medsam/multiscale.py",
         "tools/evaluate_medsam_lora.py", "tools/run_medsam_ultrasound.py",
         "scripts/evaluate.py", "scripts/summarize_results.py")
REPORT = ROOT / "reports/member_C/joint_lora_002"


def folder_for(task):
    return ROOT / "experiments" / f"C_medsam_{task}_joint_lora_002"


def now():
    return datetime.now(timezone.utc).isoformat()


def json_file(path):
    return json.loads(path.read_bytes())


def status(folder, stage, **kwargs):
    save_json(folder / "status.json", dict(stage=stage, updated_utc=now(), **kwargs))


def write_frozen(path, data):
    if path.exists():
        if json_file(path) != data:
            raise ValueError(f"Frozen state differs: {path.name}")
    else:
        save_json(path, data)


def make_plan(task):
    number, previous, init, epochs, every, lr, decoder = PLANS[task]
    base = ROOT / f"results/member_c/C-EXP-{init:03d}/config.json"
    cfg = json_file(base)
    if (cfg["task_id"] != task or cfg["splits_sha256"] != release_pins(task)["splits.csv"]
            or sha256(base) != json_file(base.with_name("run_meta.json"))["config_sha256"]
            or sha256(weight_path(cfg["checkpoint_path"])) != cfg["checkpoint_sha256"]):
        raise ValueError("Initialization mismatch")
    tiles = task == "chase_db1"
    return dict(task_id=task, experiment_id=f"C-EXP-{number:03d}", reference=f"C-EXP-{previous:03d}",
                init_id=base.parent.name, init_sha256=cfg["checkpoint_sha256"], init_config_sha256=sha256(base),
                code_commit_sha=git_head_sha(), release_hashes=release_pins(task),
                source_sha256={p:sha256(ROOT/p) for p in FILES},
                epochs=epochs, validate_every=every, lr=lr, decoder_lr=decoder, seed=42,
                rank=8, alpha=16, depth=2, trainable="last two ViT blocks Q,V LoRA + mask decoder",
                optimizer="AdamW, 5% linear warmup and cosine to 10%", weight_decay=.01, clip=1., batch_size=1,
                preprocessing="train torch bicubic BF16 AMP, val and test skimage cubic FP32",
                augmentation="flip horizontally on even epochs, also vertically on CHASE epochs 3,4 of every 4",
                policy=dict(tiles=tiles, margin=.08, context=.2),
                tile_weights=[.35, .65, .9] if tiles else [0.],
                thresholds=[.30, .40, .50, .60, .70],
                loss="0.3 BCE + 0.7 overlap on positives; weighted BCE on negatives; 512 squared",
                overlap="focal_tversky" if task=="duke_dme" else "soft_dice",
                fp_weight=.55, fn_weight=.45, focal_power=1.3333333333333333,
                negative_weight=.2 if task=="ultrasound" else 1.,
                selection=("0.7 positive Dice + 0.2 all Dice + 0.1 negative specificity"
                           if task=="ultrasound" else "0.7 positive Dice + 0.3 all Dice"),
                tie_break="positive Dice, threshold nearest 0.5, first candidate",
                gpu=torch.cuda.get_device_name(0), torch_version=str(torch.__version__),
                python_version=platform.python_version(),
                packages={p:version(p) for p in ("numpy","scipy","Pillow","scikit-image","segment-anything")})


def loss_fn(logits, target, plan):
    bce = F.binary_cross_entropy_with_logits(logits, target)
    if not target.any():
        return bce * plan["negative_weight"]
    if plan["overlap"] == "focal_tversky":
        prob = logits.sigmoid()
        tp = (prob * target).sum()
        fp = (prob * (1 - target)).sum()
        fn = ((1 - prob) * target).sum()
        index = (tp + 1.) / (tp + plan["fp_weight"]*fp + plan["fn_weight"]*fn + 1.)
        overlap = (1. - index).clamp_min(0).pow(plan["focal_power"])
    else:
        overlap = soft_dice_loss(logits, target)
    return .3*bce + .7*overlap


def augment(image, truth, boxes, epoch, retinal):
    h, w = truth.shape
    if epoch % 2 == 0:
        image, truth = image[:, ::-1], truth[:, ::-1]
        boxes = tuple((w-r, y, w-x, b) for x, y, r, b in boxes)
    if retinal and (epoch-1) % 4 >= 2:
        image, truth = image[::-1], truth[::-1]
        boxes = tuple((x, h-b, r, h-y) for x, y, r, b in boxes)
    return image, truth, boxes


def features(sam, image, plan, cache, key):
    encoder = sam.image_encoder
    if key in cache:
        x = cache[key].to(DEVICE)
    else:
        x = prefix(encoder, image, plan["depth"])
        if plan["task_id"] != "ultrasound" and len(cache) < 112:
            cache[key] = x.cpu()
    x = x.float()
    for block in encoder.blocks[-plan["depth"]:]:
        x = block(x)
    return encoder.neck(x.permute(0, 3, 1, 2))


def train_step(sam, image, truth, boxes, idx, tile, epoch, plan, cache):
    policy = plan["policy"]
    image, truth, boxes = augment(image, truth, boxes, epoch, policy["tiles"])
    key = (idx, (epoch-1) % (4 if policy["tiles"] else 2))
    # A no-grad context pass must not cache detached casts of the LoRA weights
    # for the following differentiable crop pass.
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=tile is None):
        if tile is None:
            emb = features(sam, image, plan, cache, (*key, None))
        else:
            # Backpropagate through the high-resolution crop. The full image also gets
            # a separate update, so we never keep two global attention graphs in VRAM.
            rect, box = crop_geometry(truth.shape, boxes[tile], policy["margin"])
            with torch.no_grad():
                full = features(sam, image, plan, cache, (*key, None))
                context = project_context(full, truth.shape, rect)
            x, y, r, b = rect
            image, truth, boxes = image[y:b, x:r], truth[y:b, x:r], (box,)
            local = features(sam, image, plan, cache, (*key, tile))
            emb = torch.lerp(local.float(), context, policy["context"])
        logits = predict_union_logits(sam, emb, scale_boxes(boxes, truth.shape), (512, 512), DEVICE)
    gt = torch.from_numpy(np.ascontiguousarray(truth)).to(DEVICE).float()[None, None]
    # Preserve partial coverage of subpixel vessels and tiny fluid regions.
    target = F.interpolate(gt, size=logits.shape[-2:], mode="area")
    return loss_fn(logits.float(), target, plan)


def score_counts(counts, task):
    dice = validation_score(counts)
    negative = defaultdict(list)
    for pid, _, pred, truth in counts:
        if truth == 0:
            negative[pid].append(int(pred == 0))
    specificity = mean(mean(g) for g in negative.values()) if negative else None
    score = .7*dice["positive"] + .3*dice["all"]
    if task == "ultrasound":
        if specificity is None:
            raise ValueError("Missing negative validation frames")
        score = .7*dice["positive"] + .2*dice["all"] + .1*specificity
    return dict(dice=dice, negative_specificity=specificity, score=score,
                negative_fp=sum(not truth and pred > 0 for _, _, pred, truth in counts),
                positive_empty=sum(truth > 0 and pred == 0 for _, _, pred, truth in counts))


def ranking(entry):
    return entry["score"], entry["dice"]["positive"], -abs(entry["threshold"]-.5)


@torch.no_grad()
def validate(sam, root, rows, hashes, prompts, plan, epoch):
    sam.eval()
    trials = defaultdict(list)
    torch.cuda.empty_cache()
    for j, (row, (image, prompt, tensor)) in enumerate(prefetch(rows, prompts, root, hashes), 1):
        base, local = probabilities(sam, image, prompt, plan["policy"], tensor)
        _, gt = check_pair(root, row, hashes)
        positive = gt.astype(bool)
        n = int(positive.sum())
        for weight in plan["tile_weights"]:
            prob = combine(base, local, weight)
            if not np.isfinite(prob).all():
                raise ValueError("Non-finite prediction")
            for threshold in plan["thresholds"]:
                pred = prob > threshold
                trials[weight, threshold].append((row["patient_id"], int(pred[positive].sum()),
                                                  int(pred.sum()), n))
        if j % 200 == 0:
            print("validation", epoch, j, len(rows), flush=True)
    return [dict(epoch=epoch, threshold=t, tile_weight=w, **score_counts(counts, plan["task_id"]))
            for (w, t), counts in trials.items()]


def train(task, plan, folder, base_path, root, manifest, hashes, smoke=False):
    start = time.monotonic()
    train_rows, val = ([r for r in manifest if r["split"] == split] for split in ("train", "val"))
    if smoke:
        train_rows = [r for r in train_rows if r["has_foreground"] == "1"][:8]
    strategy = json_file(base_path)["prompt_strategy"]
    prompts = image_prompts(root, train_rows, hashes, strategy)
    if not smoke:
        prompts.update(image_prompts(root, val, hashes, strategy))
        save_json(folder/"prompts.json", {k:v.boxes for k, v in prompts.items()})
    active = [r for r in train_rows if prompts[r["sample_id"]].boxes]
    work = []
    for i, row in enumerate(active):
        work.append((i, None))
        if plan["policy"]["tiles"]:
            work.extend((i, t) for t in range(len(prompts[row["sample_id"]].boxes)))
    n = len(work)
    if not n:
        raise ValueError("No active training examples")
    stats = dict(train_images=len(train_rows), active_train=len(active), steps_per_epoch=n,
                 active_negative=sum(r["has_foreground"] == "0" for r in active), validation_images=len(val))
    print(task, stats, flush=True)
    sam = load_model(task_id=task, device=DEVICE, config_path=base_path).model
    lora = enable_joint(sam, plan["depth"], plan["rank"], plan["alpha"])
    decoder = list(sam.mask_decoder.parameters())
    params = {k:v for k,v in sam.named_parameters() if v.requires_grad}
    optimizer = torch.optim.AdamW([dict(params=lora, lr=plan["lr"]), dict(params=decoder, lr=plan["decoder_lr"])],
                                  weight_decay=plan["weight_decay"])
    steps = n * plan["epochs"]
    warmup = max(1, round(steps*.05))

    def factor(step):
        if step < warmup:
            return (step+1) / warmup
        return .55 + .45*math.cos(math.pi*(step-warmup)/(steps-warmup))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
    best, offset, total_loss, elapsed = None, 0, 0., 0.
    history, cache = [], {}
    state_path = folder / "resume.pt"
    if not smoke:
        fingerprint = (sha256(folder/"recipe.json"), sha256(folder/"prompts.json"))
        if state_path.exists():
            saved = torch.load(state_path, weights_only=True, map_location="cpu")
            if saved["fingerprint"] != fingerprint or saved["params"].keys() != params.keys():
                raise ValueError("Resume inputs changed")
            sam.load_state_dict(saved["params"], strict=False)
            optimizer.load_state_dict(saved["optimizer"])
            scheduler.load_state_dict(saved["scheduler"])
            offset, best, history = saved["offset"], saved["best"], saved["history"]
            total_loss, elapsed = saved["total_loss"], saved["elapsed"]
            del saved
            print("Resumed at", offset, flush=True)

    def checkpoint(step):
        atomic_torch(state_path, dict(params=params, optimizer=optimizer.state_dict(),
                     scheduler=scheduler.state_dict(), offset=step, best=best, history=history,
                     elapsed=elapsed+time.monotonic()-start, total_loss=total_loss, fingerprint=fingerprint))
        status(folder, "TRAINING", step=step, total=steps, best=best)

    for ep in range(offset//n+1, plan["epochs"]+1):
        sam.mask_decoder.train()
        order = list(work)
        random.Random(plan["seed"]+ep).shuffle(order)
        if smoke:
            order = work[:2] if plan["policy"]["tiles"] else work[:1]
        for j, (idx, tile) in enumerate(order):
            step = (ep-1)*n + j + 1
            if step <= offset:
                continue
            row = active[idx]
            img, gt = check_pair(root, row, hashes)
            prompt = prompts[row["sample_id"]]
            optimizer.zero_grad(set_to_none=True)
            loss = train_step(sam, img, gt, prompt.boxes, idx, tile, ep, plan, cache)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params.values(), plan["clip"], error_if_nonfinite=True)
            if step == 1 or smoke:
                for label, group in (("LoRA", lora), ("decoder", decoder)):
                    if not any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in group):
                        raise RuntimeError(f"Missing {label} gradient")
                print(task, "joint gradient OK, crop", tile, flush=True)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()
            if step % 100 == 0 or step == 1:
                print(task, step, "/", steps, "loss", round(total_loss/(j+1), 5), flush=True)
                if j+1 < n and not smoke:
                    checkpoint(step)
        if smoke:
            sam.eval()
            torch.cuda.empty_cache()
            pair = probabilities(sam, img, prompt, plan["policy"])
            result = combine(*pair, plan["tile_weights"][0])
            if not np.isfinite(result).all() or result.shape != gt.shape:
                raise ValueError("Invalid smoke output")
            validate_mask((result > .5).astype(np.uint8), gt.shape)
            print(task, "train-only smoke PASS", flush=True)
            return
        item = dict(epoch=ep, train_loss=total_loss/n)
        total_loss = 0.
        if ep % plan["validate_every"] == 0 or ep == plan["epochs"]:
            status(folder, "VALIDATING", epoch=ep)
            trials = validate(sam, root, val, hashes, prompts, plan, ep)
            winner = max(trials, key=ranking)
            item.update(validation=trials, winner=winner)
            if best is None or ranking(winner) > ranking(best):
                best = winner
                atomic_torch(folder/f"best_ep{ep}.pt", params)
        history.append(item)
        save_json(folder/"history.json", history)
        checkpoint(ep*n)
        print(task, ep, "mean loss", item["train_loss"], "best", best, flush=True)
    del cache, optimizer, scheduler
    best_path = folder / f"best_ep{best['epoch']}.pt"
    sam.load_state_dict(torch.load(best_path, map_location="cpu", weights_only=True), strict=False)
    for block in sam.image_encoder.blocks[-plan["depth"]:]:
        if not all(layer.weight.abs().sum().item() > 0 for layer in (block.attn.qkv.q, block.attn.qkv.v)):
            raise ValueError("Empty adapter")
    sam = merge_joint(sam.cpu())
    relative = f"checkpoints/medsam/finetuned/medsam_{task}_joint_lora_002.pth"
    target = weight_path(relative)
    target.parent.mkdir(exist_ok=True, parents=True)
    if target.exists():
        raise FileExistsError(target)
    atomic_torch(target, sam.state_dict())
    trained = dict(**stats, selected=best, checkpoint_path=relative, checkpoint_sha256=sha256(target),
                   peak_bytes=torch.cuda.max_memory_allocated(), train_time_s=elapsed+time.monotonic()-start,
                   best_sha256=sha256(best_path), history_sha256=sha256(folder/"history.json"),
                   recipe_sha256=sha256(folder/"recipe.json"), finished_utc=now())
    save_json(folder/"trained.json", trained)
    print("TRAINED", task, best, flush=True)


def freeze(plan, trained, base_path, proof):
    base = json_file(base_path)
    selected = trained["selected"]
    if any(sha256(ROOT/p) != v for p,v in plan["source_sha256"].items()):
        raise ValueError("Source changed during training")
    cfg = {k:base[k] for k in ("spec_version","model_id","task_id","preprocess","input_size_or_patch","prompt_strategy")}
    cfg.update(experiment_id=plan["experiment_id"], source="local:medsam_joint_lora_002_" + plan["task_id"],
               dataset_version=proof["dataset_version"], splits_sha256=proof["hashes"]["splits.csv"],
               split="test", prompt_mode="auto", seed=plan["seed"], code_commit_sha=plan["code_commit_sha"],
               checkpoint_path=trained["checkpoint_path"], checkpoint_sha256=trained["checkpoint_sha256"],
               threshold=selected["threshold"], finetune=plan, selected=selected,
               adapter="models.medsam.multiscale.load_model",
               inference_policy=dict(**plan["policy"], tile_weight=selected["tile_weight"]),
               postprocess="FP32 original-space probability max over boxes, optional feathered crop fusion, threshold")
    return cfg


def evaluate_run(task, cfg, trained, folder, root, manifest, hashes):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    status(folder, "TESTING", selected=cfg["selected"])
    rows = [r for r in manifest if r["split"] == "test"]
    prompts = image_prompts(root, rows, hashes, cfg["prompt_strategy"])
    predictor = load_optimized(task_id=task, device=DEVICE, config_path=folder/"config.json")
    preds, traces = folder/"predictions", folder/"records"
    for path in (preds, traces):
        path.mkdir(exist_ok=True)
    pending = []
    config_sha = sha256(folder/"config.json")
    for row in rows:
        sid = row["sample_id"]
        boxes = [list(b) for b in prompts[sid].boxes]
        previous = ROOT / "experiments" / f"C_medsam_{task}_joint_lora_001/records" / f"{sid}.json"
        if previous.exists() and json_file(previous)["boxes"] != boxes:
            raise ValueError("Automatic boxes changed from round one")
        trace = traces / f"{sid}.json"
        if trace.exists():
            entry = json_file(trace)
            if (entry["sha256"] != sha256(preds/f"{sid}.png") or entry["boxes"] != boxes
                    or entry["config_sha256"] != config_sha):
                raise ValueError("Inconsistent prediction cache")
        else:
            pending.append(row)
    checked = False
    for i, (row, (image, prompt, tensor)) in enumerate(prefetch(pending, prompts, root, hashes), 1):
        pair = probabilities(predictor.base.model, image, prompt, cfg["inference_policy"], tensor)
        prob = combine(*pair, cfg["selected"]["tile_weight"])
        if not np.isfinite(prob).all():
            raise ValueError("Non-finite prediction")
        mask = (prob > cfg["threshold"]).astype(np.uint8)
        validate_mask(mask, image.shape[:2])
        if prompt.boxes and not checked:
            if not np.array_equal(mask, predictor.predict(image, prompt=prompt)):
                raise ValueError("Prefetched result differs from adapter")
            checked = True
        sid = row["sample_id"]
        path = preds/f"{sid}.png"
        temp = path.with_suffix(".tmp")
        Image.fromarray(mask * 255).save(temp, format="PNG")
        temp.replace(path)
        save_json(traces/f"{sid}.json", dict(boxes=prompt.boxes, sha256=sha256(path), config_sha256=config_sha))
        if i%50 == 0 or i == len(pending):
            print(task, "predictions", i+len(rows)-len(pending), "/", len(rows), flush=True)
    status(folder, "EVALUATING")
    records, summary = evaluate_directory(task, "test", preds, model="medsam", prompt_mode="auto")
    write_table(folder/"per_sample.csv", records)
    write_table(folder/"per_patient.csv", list(patients(records)))
    examples(records, {r["sample_id"]: r for r in rows}, folder, root)
    summary.update(experiment_id=cfg["experiment_id"], baseline_experiment_id=cfg["finetune"]["reference"],
                   status="PASS", prompt_strategy_id=cfg["prompt_strategy"]["protocol"])
    meta = {k:cfg[k] for k in ("task_id","model_id","experiment_id","code_commit_sha","dataset_version",
                              "splits_sha256","checkpoint_sha256","split","prompt_mode","seed")}
    meta.update(status="PASS", expected_samples=len(rows), completed_samples=len(records), failed_samples=0,
                config_sha256=config_sha, training=trained, prompted_samples=sum(bool(p.boxes) for p in prompts.values()),
                device=DEVICE, gpu=cfg["finetune"]["gpu"], evaluation_version=SPEC_VERSION,
                torch_version=str(torch.__version__), command=["python","-m","tools.run_medsam_round2","--task",task],
                eval_session_s=time.monotonic()-started, eval_peak_bytes=torch.cuda.max_memory_allocated())
    write_frozen(folder/"summary.json", summary)
    if not (folder/"run_meta.json").exists():
        save_json(folder/"run_meta.json", meta)
    register(folder, cfg, summary, json_file(folder/"run_meta.json"))
    status(folder, "PASS", experiment_id=cfg["experiment_id"], images=len(records))
    print("PASS", task, summary["all"]["metrics"]["dice"]["patient_macro"], flush=True)


def compare():
    REPORT.mkdir(exist_ok=True, parents=True)
    table = []
    for task, (number, previous, init, *rest) in PLANS.items():
        path = folder_for(task)
        if not (path/"status.json").exists() or json_file(path/"status.json")["stage"] != "PASS":
            continue
        result = json_file(path/"summary.json")
        with (path/"per_patient.csv").open(encoding="utf-8") as stream:
            cases = list(csv.DictReader(stream))
        for ref in sorted({previous, init}):
            old = json_file(ROOT/f"results/member_c/C-EXP-{ref:03d}/summary.json")
            if old["task_id"] != task or old["splits_sha256"] != result["splits_sha256"]:
                raise ValueError("Different evaluation split")
            for subset in ("all","gt_positive"):
                new, before = result[subset], old[subset]
                entry = dict(task=task, experiment=result["experiment_id"], baseline=f"C-EXP-{ref:03d}",
                             scope=subset, patients=new["n_patients"], images=new["n_images"])
                for metric in ("dice", "iou"):
                    field = ("positive_" if subset == "gt_positive" else "") + metric
                    values = [float(r[field]) for r in cases if r[field]]
                    current = new["metrics"][metric]["patient_macro"]
                    prior = before["metrics"][metric]["patient_macro"]
                    if abs(mean(values)-current) > 1e-9:
                        raise ValueError("Case aggregation failed")
                    entry.update({metric+"_before":prior, metric+"_after":current, metric+"_sd":stdev(values),
                                  metric+"_delta":current-prior})
                entry.update(negative_fp_before=before["n_negative_false_positives"],
                             negative_fp_after=new["n_negative_false_positives"],
                             positive_empty_before=before["n_complete_misses"],
                             positive_empty_after=new["n_complete_misses"], generated_utc=now())
                table.append(entry)
    if table:
        write_table(REPORT/"comparison.csv", table)
        lines = ["# 第二轮联合微调结果", "", f"生成时间 {now()}。按冻结病例等权平均，评价协议 v1.3。只列出完整测试通过的任务。",
                 "", "|任务|范围|对照|新实验|病例/图像|原 Dice|新 Dice ± 病例间标准差|变化|原 IoU|新 IoU|变化|",
                 "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|"]
        for r in table:
            lines.append("|{task}|{scope}|{baseline}|{experiment}|{patients}/{images}|{dice_before:.4f}|"
                         "{dice_after:.4f} ± {dice_sd:.4f}|{dice_delta:+.4f}|{iou_before:.4f}|{iou_after:.4f}|"
                         "{iou_delta:+.4f}|".format(**r))
        lines.extend(["", "all 为全体，gt_positive 仅含标注有前景的图像。差值按原始精度计算。"
                      "超声对照包括学习式提示和第一轮 LoRA。单种子 42，不能把变化单独归因于某个模块。",
                      "", "来源为 [实验登记](../../../results/experiment_registry.csv) 与对应逐病例记录。"
                      "训练参数见 [实验说明](../../../experiments/README.md)。"])
        (REPORT/"comparison.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def run(task, smoke):
    torch.set_num_threads(4)
    torch.cuda.reset_peak_memory_stats()
    plan = make_plan(task)
    seed_everything(plan["seed"])
    folder = folder_for(task)
    base = ROOT/"results/member_c"/plan["init_id"]/"config.json"
    root = task_root(data_root(), task)
    rows, hashes, proof = read_manifest(root, task, pins=plan["release_hashes"])
    if smoke:
        return train(task, plan, folder, base, root, rows, hashes, smoke=True)
    folder.mkdir(exist_ok=True)
    write_frozen(folder/"recipe.json", plan)
    if (folder/"status.json").exists() and json_file(folder/"status.json")["stage"] == "PASS":
        print(task, "already complete")
        return
    status(folder, "PREPARING", experiment_id=plan["experiment_id"])
    try:
        if not (folder/"trained.json").exists():
            train(task, plan, folder, base, root, rows, hashes)
        trained = json_file(folder/"trained.json")
        if trained["recipe_sha256"] != sha256(folder/"recipe.json"):
            raise ValueError("Wrong training run")
        cfg = freeze(plan, trained, base, proof)
        write_frozen(folder/"config.json", cfg)
        evaluate_run(task, cfg, trained, folder, root, rows, hashes)
    except Exception as error:
        status(folder, "FAILED", error=str(error))
        raise


def queue():
    REPORT.mkdir(exist_ok=True, parents=True)
    state = {task:"QUEUED" for task in PLANS}
    for task in PLANS:
        state[task] = "RUNNING"
        save_json(REPORT/"queue.json", dict(updated_utc=now(), tasks=state))
        print(now(), task, "START", flush=True)
        cmd = [sys.executable, "-X", "utf8", "-u", "-m", "tools.run_medsam_round2", "--task", task]
        code = subprocess.run(cmd, cwd=ROOT).returncode
        state[task] = "FAILED" if code else "PASS"
        save_json(REPORT/"queue.json", dict(updated_utc=now(), tasks=state))
        print(now(), task, state[task], flush=True)
        try:
            compare()
        except Exception:
            traceback.print_exc()
    compare()
    subprocess.run([sys.executable, "scripts/summarize_results.py", "--check"], cwd=ROOT, check=True)
    if "FAILED" in state.values():
        raise SystemExit("Some experiments failed. Check queue.json and stderr.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["all", *PLANS], default="all")
    parser.add_argument("--smoke", action="store_true", help="training split only, no experiment files")
    args = parser.parse_args()
    if args.task == "all" and not args.smoke:
        queue()
    else:
        for task in (PLANS if args.task=="all" else [args.task]):
            run(task, args.smoke)
            torch.cuda.empty_cache()
