#!/usr/bin/env bash
# Fault-tolerant sequential queue for EXP-FAZ-005 .. EXP-FAZ-009 + final aggregation.
# If any single experiment fails, its error/log is preserved and independent stages continue.

set +e
WRAPPER=/root/cv-work-sam-octa/code/run_ppu.sh
CODE=/root/cv-work-sam-octa/code
ROOT=/root/cv-work-sam-octa/failover/FAZ_3M
QLOG="$ROOT/queue_005_009.log"

mkdir -p "$ROOT"

run_stage() {
  local name="$1"
  local logpath="$2"
  shift 2
  mkdir -p "$(dirname "$logpath")"
  echo "[QUEUE $(date -Is)] START $name" | tee -a "$QLOG"
  "$WRAPPER" "$@" >"$logpath" 2>&1
  local rc=$?
  echo "[QUEUE $(date -Is)] END $name rc=$rc" | tee -a "$QLOG"
  return 0
}

echo "=== QUEUE_005_009 START $(date -Is) PID=$$ ===" | tee -a "$QLOG"

# Stage 1: Original MedSAM Auto-Box (005) & Oracle Box (006)
run_stage "EXP-FAZ-005-MEDSAM-AUTOBOX" \
  "$ROOT/EXP-FAZ-005-MEDSAM-AUTOBOX/inference.log" \
  python -u "$CODE/eval_exp_faz_005_006_prompts.py" --only 005

run_stage "EXP-FAZ-006-MEDSAM-ORACLE" \
  "$ROOT/EXP-FAZ-006-MEDSAM-ORACLE/inference.log" \
  python -u "$CODE/eval_exp_faz_005_006_prompts.py" --only 006

# Stage 2: Strict Controlled Ablation (007, 008, 009)
run_stage "EXP-FAZ-007-DECODER-ONLY" \
  "$ROOT/EXP-FAZ-007-DECODER-ONLY/train.log" \
  python -u "$CODE/train_exp_faz_ablation.py" --mode decoder_only --epochs 80 --warmup-epochs 10 --lr 1e-4 --weight-decay 1e-4 --min-lr 1e-5 --val-interval 5 --seed 42

run_stage "EXP-FAZ-008-LORA-R8" \
  "$ROOT/EXP-FAZ-008-LORA-R8/train.log" \
  python -u "$CODE/train_exp_faz_ablation.py" --mode lora_r8 --epochs 80 --warmup-epochs 10 --lr 1e-4 --weight-decay 1e-4 --min-lr 1e-5 --val-interval 5 --seed 42

run_stage "EXP-FAZ-009-JOINT-DICE" \
  "$ROOT/EXP-FAZ-009-JOINT-DICE/train.log" \
  python -u "$CODE/train_exp_faz_ablation.py" --mode joint_dice --epochs 80 --warmup-epochs 10 --lr 1e-4 --weight-decay 1e-4 --min-lr 1e-5 --val-interval 5 --seed 42

# Final Automatic Aggregation & Report + 5 Statistical Figures
run_stage "AGGREGATE_FINAL_REPORT" \
  "$ROOT/aggregate_ablation.log" \
  python -u "$CODE/aggregate_ablation_results.py" --exp-root "$ROOT"

echo "=== QUEUE_005_009 FINISHED $(date -Is) ===" | tee -a "$QLOG"
