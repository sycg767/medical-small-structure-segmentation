#!/usr/bin/env bash
set -uo pipefail

WRAPPER="/root/cv-work-sam-octa/code/run_ppu.sh"
SCRIPT="/root/cv-work-sam-octa/code/train_unified_joint_lora.py"
OUT_ROOT="/root/cv-work-sam-octa/failover/UNIFIED_JOINT_LORA"
QLOG="${OUT_ROOT}/queue_unified.log"

mkdir -p "${OUT_ROOT}/EXP-UNIFIED-CHASE_DB1" "${OUT_ROOT}/EXP-UNIFIED-ULTRASOUND"

echo "=== QUEUE_UNIFIED START $(date -Iseconds) PID=$$ ===" | tee -a "${QLOG}"

run_step() {
  local name="$1"
  local logfile="$2"
  shift 2
  echo "[QUEUE $(date -Iseconds)] START ${name}" | tee -a "${QLOG}"
  "$@" > "${logfile}" 2>&1
  local rc=$?
  echo "[QUEUE $(date -Iseconds)] END ${name} rc=${rc}" | tee -a "${QLOG}"
  return 0
}

run_step "EXP-UNIFIED-CHASE_DB1" "${OUT_ROOT}/EXP-UNIFIED-CHASE_DB1/train.log" \
  "${WRAPPER}" python3 "${SCRIPT}" \
    --task chase_db1 \
    --dataset-root /root/cv-work-sam-octa/datasets/chase_db1 \
    --epochs 80 --warmup-epochs 10 --val-interval 5 --threshold 0.50 --seed 42

run_step "EXP-UNIFIED-ULTRASOUND" "${OUT_ROOT}/EXP-UNIFIED-ULTRASOUND/train.log" \
  "${WRAPPER}" python3 "${SCRIPT}" \
    --task ultrasound \
    --dataset-root /root/cv-work-sam-octa/datasets/ultrasound \
    --epochs 12 --warmup-epochs 2 --val-interval 2 --threshold 0.50 --seed 42

echo "=== QUEUE_UNIFIED FINISHED $(date -Iseconds) ===" | tee -a "${QLOG}"
