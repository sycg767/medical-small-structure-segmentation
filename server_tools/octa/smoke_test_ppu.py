#!/usr/bin/env python3
"""Comprehensive 9-point PPU Engineering Qualification Smoke Test for SAM-OCTA.

Tests:
  1. PPU device recognition & vendor torch/torchvision integrity
  2. Official SAM ViT-H checkpoint size, SHA256, and strict=True loading
  3. LoRA_Sam injection (r=4) & trainable/frozen parameter audit
  4. Real OCTA-500 3M training image (10301) forward pass (zero-prompt & point-prompt)
  5. Official DiceLoss & backward pass + gradient health check
  6. AdamW optimizer step & parameter update/freeze invariants
  7. Atomic checkpoint save, SHA256 verification, reload, and forward-pass equivalence
  8. Full OCTA-500 3M dataset audit (200 cases, 140/10/50 split, shapes, mask domain, duplicates, albumentations)
  9. OSS write probe, local failover atomic closure, and recovery replay sync protocol
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import socket
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import albumentations as alb
import cv2
import numpy as np
import torch
import torch.optim as optim

from device_utils import get_accelerator_info, query_ppu_smi
from failover_io import FailoverRunStore, atomic_write_file, probe_oss_writable, replay_sync_to_mirror, sha256_file
from prepare_octa500_3m import extract_and_verify

EXPECTED_SAM_SIZE = 2564550879
EXPECTED_SAM_SHA256 = "a7bf3b02f3ebf1267aba913ff637d9a2d5c33d3173bb679e46d9f338c26f262e"


def load_real_case_3m(dataset_root: Path, case_id: str = "10301") -> tuple[np.ndarray, np.ndarray]:
    """Load real 3-layer [OPL_BM, ILM_OPL, FULL] image (3, 304, 304) and binary GT_FAZ (304, 304)."""
    octa_3m = dataset_root / "OCTA_3M"
    layers = ("OPL_BM", "ILM_OPL", "FULL")
    chans = []
    for layer in layers:
        p = octa_3m / "ProjectionMaps" / f"OCTA({layer})" / f"{case_id}.bmp"
        arr = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if arr is None or arr.shape != (304, 304):
            raise RuntimeError(f"Failed to read {p}")
        chans.append(arr)
    img = np.stack(chans, axis=0)  # (3, 304, 304) uint8
    lbl_p = octa_3m / "GT_FAZ" / f"{case_id}.bmp"
    lbl = cv2.imread(str(lbl_p), cv2.IMREAD_GRAYSCALE)
    if lbl is None or lbl.shape != (304, 304):
        raise RuntimeError(f"Failed to read {lbl_p}")
    return img, (lbl.astype(np.float32) / 255.0)


def run_smoke_tests(
    weights_path: Path,
    dataset_root: Path,
    mapping_path: Path,
    sam_octa_code_root: Path,
    project_root: Path,
    failover_root: Path,
    report_path: Path,
) -> dict[str, Any]:
    if str(sam_octa_code_root) not in sys.path:
        sys.path.insert(0, str(sam_octa_code_root))

    from segment_anything import sam_model_registry
    from segment_anything.utils.transforms import ResizeLongestSide
    from sam_lora_image_encoder import LoRA_Sam
    from loss_functions import DiceLoss

    t_start = time.time()
    report: dict[str, Any] = {
        "qualification_level": "ENGINEERING QUALIFICATION",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hostname": socket.gethostname(),
        "paths": {
            "weights_path": str(weights_path),
            "dataset_root": str(dataset_root),
            "mapping_path": str(mapping_path),
            "sam_octa_code_root": str(sam_octa_code_root),
            "project_root": str(project_root),
            "failover_root": str(failover_root),
        },
        "tests": {},
    }

    # --- Test 1: PPU Device Recognition & Vendor Stack ---
    print("[Test 1/9] PPU device recognition & vendor stack...", flush=True)
    import torchvision
    assert "/usr/local/" in torch.__file__, f"Vendor torch shadowed: {torch.__file__}"
    assert "/usr/local/" in torchvision.__file__, f"Vendor torchvision shadowed: {torchvision.__file__}"
    assert torch.cuda.is_available(), "torch.cuda.is_available() is False!"
    device = torch.device("cuda:0")
    acc_info = get_accelerator_info("0")
    ppu_smi_out = query_ppu_smi()
    # Quick FP32 & BF16 matmul probe
    a32 = torch.randn(512, 512, device=device, dtype=torch.float32, requires_grad=True)
    b32 = torch.randn(512, 512, device=device, dtype=torch.float32)
    c32 = (a32 @ b32).sum()
    c32.backward()
    assert torch.isfinite(c32) and torch.isfinite(a32.grad).all()
    bf16_ok = False
    try:
        a16 = torch.randn(256, 256, device=device, dtype=torch.bfloat16)
        b16 = torch.randn(256, 256, device=device, dtype=torch.bfloat16)
        c16 = (a16 @ b16).sum()
        bf16_ok = bool(torch.isfinite(c16).item())
    except Exception:
        bf16_ok = False
    cap = None
    try:
        cap = list(torch.cuda.get_device_capability(0))
    except Exception:
        cap = None
    report["tests"]["1_ppu_device"] = {
        "status": "PASS",
        "torch_version": torch.__version__,
        "torch_file": torch.__file__,
        "torchvision_version": torchvision.__version__,
        "torchvision_file": torchvision.__file__,
        "cuda_available": True,
        "device_count": torch.cuda.device_count(),
        "device_name": torch.cuda.get_device_name(0),
        "device_capability": cap,
        "accelerator_info": acc_info,
        "ppu_smi_available": ppu_smi_out is not None,
        "fp32_matmul_backward_ok": True,
        "bf16_matmul_ok": bf16_ok,
    }
    print(f"  PASS: {torch.cuda.get_device_name(0)}, torch={torch.__version__}, bf16_ok={bf16_ok}", flush=True)

    # --- Test 2: SAM ViT-H Strict Weight Loading ---
    print("[Test 2/9] SAM ViT-H weight integrity & strict loading...", flush=True)
    t2 = time.time()
    w_size = weights_path.stat().st_size
    assert w_size == EXPECTED_SAM_SIZE, f"Weight size mismatch: {w_size} != {EXPECTED_SAM_SIZE}"
    w_sha = sha256_file(weights_path)
    assert w_sha == EXPECTED_SAM_SHA256, f"Weight SHA256 mismatch: {w_sha} != {EXPECTED_SAM_SHA256}"
    sam = sam_model_registry["vit_h"](checkpoint=None)
    raw_sd = torch.load(weights_path, map_location="cpu", weights_only=True)
    incompat = sam.load_state_dict(raw_sd, strict=True)
    assert len(incompat.missing_keys) == 0 and len(incompat.unexpected_keys) == 0
    total_sam_params = sum(p.numel() for p in sam.parameters())
    report["tests"]["2_sam_vit_h_strict_load"] = {
        "status": "PASS",
        "size_bytes": w_size,
        "sha256": w_sha,
        "strict_load_missing_keys": len(incompat.missing_keys),
        "strict_load_unexpected_keys": len(incompat.unexpected_keys),
        "total_sam_params": total_sam_params,
        "elapsed_sec": round(time.time() - t2, 2),
    }
    print(f"  PASS: strict=True loaded {total_sam_params:,} params in {time.time() - t2:.1f}s", flush=True)

    # --- Test 3: LoRA Injection ---
    print("[Test 3/9] LoRA_Sam injection (r=4)...", flush=True)
    torch.manual_seed(42)
    lora_sam = LoRA_Sam(sam, r=4).to(device)
    trainable_params = [(n, p) for n, p in lora_sam.named_parameters() if p.requires_grad]
    frozen_params = [(n, p) for n, p in lora_sam.named_parameters() if not p.requires_grad]
    n_trainable = sum(p.numel() for _, p in trainable_params)
    n_frozen = sum(p.numel() for _, p in frozen_params)
    assert len(lora_sam.w_As) == 64 and len(lora_sam.w_Bs) == 64, "Expected 32 blocks * 2 (q,v) = 64 LoRA pairs"
    assert n_trainable > 0 and n_frozen == total_sam_params
    report["tests"]["3_lora_injection"] = {
        "status": "PASS",
        "lora_rank": 4,
        "num_lora_a_layers": len(lora_sam.w_As),
        "num_lora_b_layers": len(lora_sam.w_Bs),
        "trainable_param_tensors": len(trainable_params),
        "trainable_param_count": n_trainable,
        "frozen_param_count": n_frozen,
        "trainable_ratio_pct": round(100.0 * n_trainable / (n_trainable + n_frozen), 4),
    }
    print(f"  PASS: {n_trainable:,} trainable LoRA params ({len(trainable_params)} tensors), {n_frozen:,} frozen", flush=True)

    # --- Test 4: Real Training Image Forward Pass ---
    print("[Test 4/9] Real OCTA-500 3M training image (10301) forward pass...", flush=True)
    t4 = time.time()
    img_np, lbl_np = load_real_case_3m(dataset_root, "10301")
    sam_transform = ResizeLongestSide(1024)
    img_t = torch.from_numpy(img_np).unsqueeze(0).to(device=device, dtype=torch.float32)  # (1, 3, 304, 304)
    lbl_t = torch.from_numpy(lbl_np).unsqueeze(0).unsqueeze(0).to(device=device, dtype=torch.float32)  # (1, 1, 304, 304)
    orig_size = tuple(img_t.shape[-2:])
    img_1024 = sam_transform.apply_image_torch(img_t)

    # 4a. Official SAM-OCTA zero-prompt dummy point (-100, -100) label 0
    zero_pts = torch.tensor([[[-100.0, -100.0]]], device=device, dtype=torch.float32)
    zero_pts_1024 = sam_transform.apply_coords_torch(zero_pts, orig_size)
    zero_lbls = torch.tensor([[0.0]], device=device, dtype=torch.float32)

    lora_sam.train()
    preds_zero = lora_sam(img_1024, orig_size, zero_pts_1024, zero_lbls)
    assert tuple(preds_zero.shape) == (1, 1, 304, 304), f"Unexpected pred shape: {preds_zero.shape}"
    assert torch.isfinite(preds_zero).all(), "Non-finite predictions in zero-prompt forward"
    assert float(preds_zero.min()) >= 0.0 and float(preds_zero.max()) <= 1.0

    # 4b. Point-prompted forward pass (centroid of FAZ positive + corner negative)
    ys, xs = np.where(lbl_np > 0.5)
    pos_x, pos_y = float(xs.mean()), float(ys.mean())
    prompt_pts = torch.tensor([[[pos_x, pos_y], [10.0, 10.0]]], device=device, dtype=torch.float32)
    prompt_pts_1024 = sam_transform.apply_coords_torch(prompt_pts, orig_size)
    prompt_lbls = torch.tensor([[1.0, 0.0]], device=device, dtype=torch.float32)
    with torch.no_grad():
        preds_pt = lora_sam(img_1024, orig_size, prompt_pts_1024, prompt_lbls)
    assert tuple(preds_pt.shape) == (1, 1, 304, 304) and torch.isfinite(preds_pt).all()
    report["tests"]["4_real_image_forward"] = {
        "status": "PASS",
        "case_id": "10301",
        "input_shape": list(img_t.shape),
        "resized_input_shape": list(img_1024.shape),
        "output_shape": list(preds_zero.shape),
        "zero_prompt_pred_range": [round(float(preds_zero.min()), 6), round(float(preds_zero.max()), 6)],
        "point_prompt_pred_range": [round(float(preds_pt.min()), 6), round(float(preds_pt.max()), 6)],
        "elapsed_sec": round(time.time() - t4, 2),
    }
    print(f"  PASS: case 10301 forward shape={tuple(preds_zero.shape)} in {time.time() - t4:.2f}s", flush=True)

    # --- Test 5: Dice Loss & Backward Pass ---
    print("[Test 5/9] DiceLoss & backward pass...", flush=True)
    t5 = time.time()
    loss_fn = DiceLoss()
    loss = loss_fn(preds_zero, lbl_t)
    assert torch.isfinite(loss), f"Non-finite DiceLoss: {loss}"
    loss.backward()
    grad_norms = {}
    nonzero_grad_tensors = 0
    for name, p in trainable_params:
        assert p.grad is not None, f"Missing grad on trainable param {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad on {name}"
        gn = float(p.grad.norm().item())
        grad_norms[name] = gn
        if gn > 0.0:
            nonzero_grad_tensors += 1
    for name, p in frozen_params:
        assert p.grad is None, f"Unexpected grad on frozen param {name}"
    assert nonzero_grad_tensors > 0, "All LoRA gradients were zero!"
    total_grad_norm = float(np.sqrt(sum(v * v for v in grad_norms.values())))
    report["tests"]["5_dice_loss_backward"] = {
        "status": "PASS",
        "dice_loss_step0": round(float(loss.item()), 6),
        "trainable_tensors_with_grad": len(grad_norms),
        "nonzero_grad_tensors": nonzero_grad_tensors,
        "total_grad_l2_norm": round(total_grad_norm, 6),
        "frozen_grads_all_none": True,
        "peak_memory_gib": round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2),
        "elapsed_sec": round(time.time() - t5, 2),
    }
    print(
        f"  PASS: loss={loss.item():.4f}, grad_norm={total_grad_norm:.4f}, "
        f"nonzero={nonzero_grad_tensors}/{len(grad_norms)}, peak_mem={report['tests']['5_dice_loss_backward']['peak_memory_gib']:.2f} GiB",
        flush=True,
    )

    # --- Test 6: Optimizer Update & Weight Invariants ---
    print("[Test 6/9] AdamW optimizer step & weight invariants...", flush=True)
    before_trainable = {n: p.detach().clone() for n, p in trainable_params}
    frozen_probe_name, frozen_probe_param = frozen_params[0]
    before_frozen = frozen_probe_param.detach().clone()

    optimizer = optim.AdamW([p for _, p in trainable_params], lr=1e-3, weight_decay=1e-4)
    optimizer.step()
    optimizer.zero_grad()

    changed_tensors = 0
    total_delta_sq = 0.0
    for n, p in trainable_params:
        assert torch.isfinite(p).all(), f"Non-finite weight after step: {n}"
        d = float((p.detach() - before_trainable[n]).norm().item())
        if d > 0.0:
            changed_tensors += 1
            total_delta_sq += d * d
    frozen_delta = float((frozen_probe_param.detach() - before_frozen).norm().item())
    assert changed_tensors > 0 and frozen_delta == 0.0

    # Run 2nd forward pass to verify updated model runs cleanly
    with torch.no_grad():
        preds_after = lora_sam(img_1024, orig_size, zero_pts_1024, zero_lbls)
        loss_after = float(loss_fn(preds_after, lbl_t).item())
    assert np.isfinite(loss_after)
    report["tests"]["6_optimizer_update"] = {
        "status": "PASS",
        "optimizer": "AdamW(lr=1e-3, weight_decay=1e-4)",
        "changed_trainable_tensors": changed_tensors,
        "total_weight_delta_l2": round(float(np.sqrt(total_delta_sq)), 6),
        "frozen_probe_delta": frozen_delta,
        "loss_after_1_step": round(loss_after, 6),
    }
    print(f"  PASS: {changed_tensors} trainable tensors updated, frozen_delta={frozen_delta}, loss_after={loss_after:.4f}", flush=True)

    # --- Test 7: Checkpoint Save, SHA256 Verify, Reload & Equivalence ---
    print("[Test 7/9] Checkpoint atomic save, SHA256 verify, and reload...", flush=True)
    t7 = time.time()
    ckpt_dir = failover_root / "smoke_test_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "lora_sam_smoke.pth"
    ckpt_tmp = ckpt_dir / "lora_sam_smoke.pth.partial"

    lora_sam.eval()
    with torch.no_grad():
        ref_out = lora_sam(img_1024, orig_size, zero_pts_1024, zero_lbls).cpu()

    lora_state = {
        "lora_rank": 4,
        "w_a": {f"w_a_{i:03d}": w.weight.detach().cpu() for i, w in enumerate(lora_sam.w_As)},
        "w_b": {f"w_b_{i:03d}": w.weight.detach().cpu() for i, w in enumerate(lora_sam.w_Bs)},
        "optimizer": optimizer.state_dict(),
    }
    with ckpt_tmp.open("wb") as f:
        torch.save(lora_state, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(ckpt_tmp, ckpt_path)
    ckpt_size = ckpt_path.stat().st_size
    ckpt_sha = sha256_file(ckpt_path)

    # Perturb LoRA weights in-memory, then reload from saved checkpoint and verify exact restoration
    with torch.no_grad():
        for w in lora_sam.w_Bs:
            w.weight.zero_()
        perturbed_out = lora_sam(img_1024, orig_size, zero_pts_1024, zero_lbls).cpu()

    assert sha256_file(ckpt_path) == ckpt_sha
    reloaded = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    with torch.no_grad():
        for i, w in enumerate(lora_sam.w_As):
            w.weight.copy_(reloaded["w_a"][f"w_a_{i:03d}"].to(device))
        for i, w in enumerate(lora_sam.w_Bs):
            w.weight.copy_(reloaded["w_b"][f"w_b_{i:03d}"].to(device))
        restored_out = lora_sam(img_1024, orig_size, zero_pts_1024, zero_lbls).cpu()

    max_diff_restored = float((ref_out - restored_out).abs().max().item())
    max_diff_perturbed = float((ref_out - perturbed_out).abs().max().item())
    assert max_diff_restored < 1e-6, f"Reload output mismatch: {max_diff_restored}"
    report["tests"]["7_checkpoint_save_sha_reload"] = {
        "status": "PASS",
        "checkpoint_path": str(ckpt_path),
        "size_bytes": ckpt_size,
        "sha256": ckpt_sha,
        "max_abs_diff_after_reload": max_diff_restored,
        "max_abs_diff_when_zeroed": round(max_diff_perturbed, 6),
        "elapsed_sec": round(time.time() - t7, 2),
    }
    print(f"  PASS: ckpt={ckpt_size:,}B sha={ckpt_sha[:16]}... max_diff={max_diff_restored:.2e}", flush=True)

    # --- Test 8: Full Dataset & Augmentation Pipeline Verification ---
    print("[Test 8/9] Full OCTA-500 3M dataset & albumentations audit...", flush=True)
    t8 = time.time()
    ds_manifest = extract_and_verify(Path("."), mapping_path, dataset_root, verify_only=True)
    # Test official albumentations pipeline from SAM-OCTA-extend/dataset.py
    aug = alb.Compose([
        alb.RandomBrightnessContrast(p=1.0),
        alb.CLAHE(p=1.0),
        alb.VerticalFlip(p=0.5),
        alb.HorizontalFlip(p=0.5),
        alb.AdvancedBlur(p=1.0),
    ])
    aug_res = aug(image=img_np.transpose(1, 2, 0), mask=lbl_np)
    assert aug_res["image"].shape == (304, 304, 3) and aug_res["mask"].shape == (304, 304)
    report["tests"]["8_dataset_verification"] = {
        "status": "PASS",
        "total_cases": ds_manifest["total_cases"],
        "total_files": ds_manifest["total_files"],
        "splits": ds_manifest["splits"],
        "image_shape": ds_manifest["image_shape"],
        "mask_values": ds_manifest["mask_values"],
        "faz_fg_pixels": ds_manifest["faz_fg_pixels"],
        "physiological_layer_check": ds_manifest["physiological_layer_check_passed"],
        "duplicate_full_projection_groups": ds_manifest["duplicate_full_projection_groups"],
        "cross_split_duplicates": ds_manifest["cross_split_duplicates"],
        "sha256sums_file_sha256": ds_manifest["sha256sums_file_sha256"],
        "albumentations_pipeline_ok": True,
        "elapsed_sec": round(time.time() - t8, 2),
    }
    print(f"  PASS: 200 cases (140/10/50), 800 BMPs verified, albumentations OK", flush=True)

    # --- Test 9: OSS Write-Failure Fallback & Recovery Replay Protocol ---
    print("[Test 9/9] OSS write probe, local failover & recovery replay sync...", flush=True)
    live_oss_probe = probe_oss_writable(project_root)
    sim_failure = live_oss_probe["writable"]  # If real OSS fails, test live failure directly; else inject fault
    run_id = "smoke_failover_qual_001"
    store = FailoverRunStore(
        local_failover_root=failover_root,
        oss_mirror_root=project_root,
        run_id=run_id,
        device_name=torch.cuda.get_device_name(0),
        simulate_oss_failure=sim_failure,
    )
    store.save_bytes("config.json", json.dumps({"model": "vit_h", "lora_r": 4, "fov": "3M", "label": "FAZ"}).encode())
    store.save_bytes("metrics.json", json.dumps({"smoke_loss_step0": float(loss.item())}).encode())
    # Copy the smoke checkpoint into the failover run directory and register it
    shutil.copy2(ckpt_path, store.local_root / "lora_sam_smoke.pth")
    store.register_existing_local("lora_sam_smoke.pth")
    manifest_path, f_manifest = store.finalize_manifest()
    assert f_manifest["oss_failover_status"] == "LOCAL_COMPLETE_OSS_MIRROR_PENDING"

    # Recovery replay sync test to a clean mock recovered target
    mock_mirror = Path(tempfile.mkdtemp(prefix="sam_octa_mock_oss_recovery_"))
    try:
        receipt = replay_sync_to_mirror(manifest_path, mirror_root_override=mock_mirror)
        assert receipt["oss_failover_status"] == "OSS_MIRRORED_COMPLETE"
        assert receipt["file_count"] == 3
        for fitem in receipt["files"]:
            assert Path(fitem["dest"]).is_file()
            assert sha256_file(Path(fitem["dest"])) == fitem["sha256"]
    finally:
        shutil.rmtree(mock_mirror, ignore_errors=True)

    # Reset manifest status honestly to LOCAL_COMPLETE_OSS_MIRROR_PENDING since real OSS was NOT mirrored
    if not live_oss_probe["writable"]:
        f_manifest["oss_failover_status"] = "LOCAL_COMPLETE_OSS_MIRROR_PENDING"
        f_manifest["recovery_replay_self_test"] = "PASS (verified on temporary mock mirror; real /workspace still EIO)"
        for item in f_manifest["artifacts"]:
            item["mirrored"] = False
        atomic_write_file(manifest_path, (json.dumps(f_manifest, indent=2) + "\n").encode("utf-8"))

    report["tests"]["9_oss_failover_and_recovery"] = {
        "status": "PASS",
        "live_oss_probe": live_oss_probe,
        "failover_triggered_by": "real_oss_error" if not live_oss_probe["writable"] else "fault_injection",
        "local_manifest_path": str(manifest_path),
        "failover_status_before_replay": "LOCAL_COMPLETE_OSS_MIRROR_PENDING",
        "recovery_replay_synced_files": receipt["file_count"],
        "recovery_replay_status": receipt["oss_failover_status"],
        "actual_oss_failover_status": (
            "LOCAL_COMPLETE_OSS_MIRROR_PENDING" if not live_oss_probe["writable"] else "NORMAL"
        ),
    }
    print(
        f"  PASS: live_oss_writable={live_oss_probe['writable']} "
        f"(errno={live_oss_probe.get('errno')}), failover+replay PASS",
        flush=True,
    )

    all_passed = all(v.get("status") == "PASS" for v in report["tests"].values())
    report["overall_status"] = "PASS" if all_passed else "FAIL"
    report["total_elapsed_sec"] = round(time.time() - t_start, 2)
    atomic_write_file(report_path, (json.dumps(report, indent=2) + "\n").encode("utf-8"))
    print(f"\n=== ALL 9 TESTS {report['overall_status']} in {report['total_elapsed_sec']}s ===", flush=True)
    print(f"Report saved to: {report_path}", flush=True)
    if not all_passed:
        sys.exit(1)
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="Run 9-point SAM-OCTA PPU engineering qualification smoke test.")
    p.add_argument("--weights", type=Path, default=Path("/root/cv-work-sam-octa/inputs/sam_vit_h_4b8939.pth"))
    p.add_argument("--dataset-root", type=Path, default=Path("/root/cv-work-sam-octa/datasets/OCTA-500"))
    p.add_argument("--mapping", type=Path, default=Path("/root/cv-work-sam-octa/code/octa500_3m_mapping.json"))
    p.add_argument("--sam-octa-code", type=Path, default=Path("/root/cv-work-sam-octa/code/SAM-OCTA-extend"))
    p.add_argument("--project-root", type=Path, default=Path("/workspace/research/cv-work-sam-octa"))
    p.add_argument("--failover-root", type=Path, default=Path("/root/cv-work-sam-octa/failover"))
    p.add_argument("--report", type=Path, default=Path("/root/cv-work-sam-octa/failover/ppu_qualification_report.json"))
    args = p.parse_args()
    run_smoke_tests(
        weights_path=args.weights,
        dataset_root=args.dataset_root,
        mapping_path=args.mapping,
        sam_octa_code_root=args.sam_octa_code,
        project_root=args.project_root,
        failover_root=args.failover_root,
        report_path=args.report,
    )


if __name__ == "__main__":
    main()
