#!/usr/bin/env bash
set -o pipefail

WRAPPER="/root/cv-work-sam-octa/code/run_ppu.sh"
CODE="/root/cv-work-sam-octa/code"
OUT_ROOT="/root/cv-work-sam-octa/failover/RESIDUAL_CBAM"
QLOG="${OUT_ROOT}/queue_cbam.log"
STATUS_JSONL="${OUT_ROOT}/queue_status.jsonl"

mkdir -p \
  "${OUT_ROOT}/EXP-CBAM-001-FAZ" \
  "${OUT_ROOT}/EXP-CBAM-002-CHASE_DB1" \
  "${OUT_ROOT}/EXP-CBAM-003-ULTRASOUND"

echo "=== QUEUE_RESIDUAL_CBAM START $(date -Iseconds) PID=$$ ===" | tee -a "${QLOG}"

wait_for_ppu_idle() {
  source /usr/local/PPU_SDK/envsetup.sh >/dev/null 2>&1 || true
  export PATH=/usr/local/bin:$PATH
  while true; do
    local busy
    busy=$(ppu-smi 2>/dev/null | awk '/ 0 .* C / {print $0}')
    if [ -z "${busy}" ]; then
      break
    fi
    echo "[QUEUE $(date -Iseconds)] WAITING_FOR_PPU_IDLE (other process active)" | tee -a "${QLOG}"
    sleep 30
  done
}

TRAIN_OK=1

run_stage() {
  local name="$1"
  local logfile="$2"
  shift 2
  wait_for_ppu_idle
  local t_start
  t_start=$(date -Iseconds)
  echo "[QUEUE ${t_start}] START ${name}" | tee -a "${QLOG}"
  "$@" > "${logfile}" 2>&1 &
  local cpid=$!
  echo "{\"stage\":\"${name}\",\"pid\":${cpid},\"start\":\"${t_start}\",\"status\":\"RUNNING\"}" >> "${STATUS_JSONL}"
  wait "${cpid}"
  local rc=$?
  local t_end
  t_end=$(date -Iseconds)
  local st="PASS"
  if [ "${rc}" -ne 0 ]; then
    st="FAILED"
    TRAIN_OK=0
  fi
  echo "[QUEUE ${t_end}] END ${name} pid=${cpid} rc=${rc} status=${st}" | tee -a "${QLOG}"
  echo "{\"stage\":\"${name}\",\"pid\":${cpid},\"start\":\"${t_start}\",\"end\":\"${t_end}\",\"rc\":${rc},\"status\":\"${st}\"}" >> "${STATUS_JSONL}"
  return 0
}

# Stages 2-4: Train + Validation (test strictly locked until all 3 complete validation)
run_stage "EXP-CBAM-001-FAZ_TRAIN" "${OUT_ROOT}/EXP-CBAM-001-FAZ/train.log" \
  "${WRAPPER}" python3 "${CODE}/train_residual_cbam.py" --train --task faz --seed 42 --resume

run_stage "EXP-CBAM-002-CHASE_DB1_TRAIN" "${OUT_ROOT}/EXP-CBAM-002-CHASE_DB1/train.log" \
  "${WRAPPER}" python3 "${CODE}/train_residual_cbam.py" --train --task chase_db1 --seed 42 --resume

run_stage "EXP-CBAM-003-ULTRASOUND_TRAIN" "${OUT_ROOT}/EXP-CBAM-003-ULTRASOUND/train.log" \
  "${WRAPPER}" python3 "${CODE}/train_residual_cbam.py" --train --task ultrasound --seed 42 --resume

# Stages 5-7: Freeze selection -> Unified Test Evaluation -> Final Aggregation & 9 Figures
if [ "${TRAIN_OK}" -eq 1 ]; then
  run_stage "EXP-CBAM-001-FAZ_TEST" "${OUT_ROOT}/EXP-CBAM-001-FAZ/test.log" \
    "${WRAPPER}" python3 "${CODE}/train_residual_cbam.py" --eval-test --task faz
  run_stage "EXP-CBAM-002-CHASE_DB1_TEST" "${OUT_ROOT}/EXP-CBAM-002-CHASE_DB1/test.log" \
    "${WRAPPER}" python3 "${CODE}/train_residual_cbam.py" --eval-test --task chase_db1
  run_stage "EXP-CBAM-003-ULTRASOUND_TEST" "${OUT_ROOT}/EXP-CBAM-003-ULTRASOUND/test.log" \
    "${WRAPPER}" python3 "${CODE}/train_residual_cbam.py" --eval-test --task ultrasound
  run_stage "AGGREGATE_RESIDUAL_CBAM" "${OUT_ROOT}/aggregate_cbam.log" \
    "${WRAPPER}" python3 "${CODE}/aggregate_residual_cbam.py"
else
  echo "[QUEUE $(date -Iseconds)] BLOCKED TEST_AND_AGGREGATE: One or more training stages failed." | tee -a "${QLOG}"
fi

echo "=== QUEUE_RESIDUAL_CBAM FINISHED $(date -Iseconds) TRAIN_OK=${TRAIN_OK} ===" | tee -a "${QLOG}"
