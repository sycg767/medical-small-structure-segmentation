#!/usr/bin/env bash
# Independent PPU environment wrapper for SAM-OCTA (CV_work)
# Follows JSRY_PPU服务器通用说明.md: loads vendor PPU SDK & /usr/local/bin/python,
# attaches isolated project overlay without modifying/shadowing vendor torch/torchvision.

# Vendor envsetup.sh may reference unset vars or return non-zero; source before set -u.
if [ -f /usr/local/PPU_SDK/envsetup.sh ]; then
  # shellcheck disable=SC1091
  source /usr/local/PPU_SDK/envsetup.sh >/dev/null 2>&1 || true
fi

export PATH="/usr/local/bin:${PATH}"
export PYTHONUTF8=1
export PYTHONIOENCODING=utf-8
export MPLBACKEND=Agg
export NO_ALBUMENTATIONS_UPDATE=1

set -euo pipefail

export SAM_OCTA_PROJECT_ROOT="${SAM_OCTA_PROJECT_ROOT:-/workspace/research/cv-work-sam-octa}"
export SAM_OCTA_SCRATCH_ROOT="${SAM_OCTA_SCRATCH_ROOT:-/root/cv-work-sam-octa}"
export SAM_OCTA_FAILOVER_ROOT="${SAM_OCTA_FAILOVER_ROOT:-/root/cv-work-sam-octa/failover}"
export SAM_OCTA_DATASET_ROOT="${SAM_OCTA_DATASET_ROOT:-/root/cv-work-sam-octa/datasets/OCTA-500}"
export SAM_OCTA_WEIGHTS_PATH="${SAM_OCTA_WEIGHTS_PATH:-/root/cv-work-sam-octa/inputs/sam_vit_h_4b8939.pth}"
export SAM_OCTA_CODE_ROOT="${SAM_OCTA_CODE_ROOT:-/root/cv-work-sam-octa/code/SAM-OCTA-extend}"

ENV_ROOT="${SAM_OCTA_SCRATCH_ROOT}/env"
SITE_OVERLAY="${ENV_ROOT}/site-packages"
export PYTHONPATH="${ENV_ROOT}:${SITE_OVERLAY}:${SAM_OCTA_SCRATCH_ROOT}/code${PYTHONPATH:+:${PYTHONPATH}}"

if [ "${1:-}" = "--check" ]; then
  echo "hostname=$(hostname)"
  echo "python=$(command -v python)"
  echo "ppu-smi=$(command -v ppu-smi || echo NOT_FOUND)"
  python -c '
import torch, torchvision, numpy, scipy, cv2, albumentations, safetensors, einops, PIL, pyarrow, segment_anything, matplotlib, openpyxl
assert "/usr/local/" in torch.__file__, f"Vendor torch shadowed: {torch.__file__}"
assert "/usr/local/" in torchvision.__file__, f"Vendor torchvision shadowed: {torchvision.__file__}"
print(f"torch={torch.__version__} ({torch.__file__})")
print(f"torchvision={torchvision.__version__} ({torchvision.__file__})")
print(f"cuda_available={torch.cuda.is_available()} count={torch.cuda.device_count()}")
if torch.cuda.is_available():
    print(f"device_0={torch.cuda.get_device_name(0)}")
print("WRAPPER_CHECK_OK")
'
  exit 0
fi

if [ "$#" -eq 0 ]; then
  echo "Usage: $0 [--check | <command> [args...]]" >&2
  exit 2
fi

exec "$@"
