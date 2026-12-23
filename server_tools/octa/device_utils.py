"""PPU-compatible accelerator inspection utilities replacing NVIDIA-only GPUtil/NVML."""

from __future__ import annotations

import shutil
import subprocess
from typing import Any

import torch


def get_accelerator_info(device_ids: str = "0") -> list[dict[str, Any]]:
    """Return memory/device stats via torch.cuda without requiring GPUtil or NVML."""
    infos: list[dict[str, Any]] = []
    if not torch.cuda.is_available():
        return infos

    requested = [int(x.strip()) for x in str(device_ids).split(",") if x.strip().isdigit()]
    count = torch.cuda.device_count()
    indices = [i for i in requested if 0 <= i < count] or list(range(count))

    for idx in indices:
        props = torch.cuda.get_device_properties(idx)
        try:
            free_b, total_b = torch.cuda.mem_get_info(idx)
        except Exception:
            total_b = int(props.total_memory)
            free_b = max(0, total_b - int(torch.cuda.memory_allocated(idx)))
        used_b = max(0, total_b - free_b)
        infos.append(
            {
                "id": idx,
                "name": props.name,
                "total_gib": round(total_b / (1024 ** 3), 2),
                "used_gib": round(used_b / (1024 ** 3), 2),
                "free_gib": round(free_b / (1024 ** 3), 2),
                "total_bytes": int(total_b),
                "free_bytes": int(free_b),
            }
        )
    return infos


def print_accelerator_summary(device_ids: str = "0") -> list[dict[str, Any]]:
    """Drop-in replacement for GPUtil.getGPUs() summary printing in SAM-OCTA."""
    infos = get_accelerator_info(device_ids=device_ids)
    if not infos:
        print("[device_utils] No CUDA/PPU accelerator detected; running on CPU.")
        return infos
    for info in infos:
        print(
            f"Accelerator {info['id']} ({info['name']}): "
            f"Total={info['total_gib']:.2f} GiB, "
            f"Used={info['used_gib']:.2f} GiB, "
            f"Free={info['free_gib']:.2f} GiB"
        )
    return infos


def query_ppu_smi() -> str | None:
    """Return raw `ppu-smi` output if available on the host."""
    exe = shutil.which("ppu-smi")
    if not exe:
        return None
    res = subprocess.run([exe], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=15)
    return res.stdout if res.returncode == 0 else None
