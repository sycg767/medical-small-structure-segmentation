#!/usr/bin/env bash
set -o pipefail

WRAPPER="/root/cv-work-sam-octa/code/run_ppu.sh"
CODE="/root/cv-work-sam-octa/code"
OUT_ROOT="/root/cv-work-sam-octa/failover/ULTRASOUND_OPT_V2"
QLOG="${OUT_ROOT}/queue_us_v2.log"
STATUS_JSONL="${OUT_ROOT}/queue_status.jsonl"

mkdir -p \
  "${OUT_ROOT}/EXP-US-V2-001-CALIBRATION" \
  "${OUT_ROOT}/EXP-US-V2-002-NEGATIVE-WEIGHT" \
  "${OUT_ROOT}/EXP-US-V2-003-BALANCED-SAMPLING" \
  "${OUT_ROOT}/EXP-US-V2-004-TVERSKY" \
  "${OUT_ROOT}/EXP-US-V2-005-COMBINED"

echo "=== QUEUE_US_V2 START $(date -Iseconds) PID=$$ ===" | tee -a "${QLOG}"

wait_for_ppu_idle() {
  source /usr/local/PPU_SDK/envsetup.sh >/dev/null 2>&1 || true
  export PATH=/usr/local/bin:$PATH
  while true; do
    local busy
    busy=$(ppu-smi 2>/dev/null | awk '/python3|torch|cuda/ && $2 != "N/A" {print $0} / 0 .* C / {print $0}')
    if [ -z "${busy}" ]; then
      break
    fi
    echo "[QUEUE $(date -Iseconds)] WAITING_FOR_PPU_IDLE (other process active)" | tee -a "${QLOG}"
    sleep 30
  done
}

ALL_OK=1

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
    ALL_OK=0
  fi
  echo "[QUEUE ${t_end}] END ${name} pid=${cpid} rc=${rc} status=${st}" | tee -a "${QLOG}"
  echo "{\"stage\":\"${name}\",\"pid\":${cpid},\"start\":\"${t_start}\",\"end\":\"${t_end}\",\"rc\":${rc},\"status\":\"${st}\"}" >> "${STATUS_JSONL}"
  return 0
}

run_stage "STAGE_0_PREFLIGHT" "${OUT_ROOT}/preflight.log" \
  bash -c "set -e; for m in neg_weight balanced tversky combined; do ${WRAPPER} python3 ${CODE}/train_us_v2.py --mode \$m --preflight-only; done"

run_stage "EXP-US-V2-001-CALIBRATION" "${OUT_ROOT}/EXP-US-V2-001-CALIBRATION/calibration.log" \
  "${WRAPPER}" python3 "${CODE}/run_us_v2_001_calibration.py"

run_stage "EXP-US-V2-002-NEGATIVE-WEIGHT" "${OUT_ROOT}/EXP-US-V2-002-NEGATIVE-WEIGHT/train.log" \
  "${WRAPPER}" python3 "${CODE}/train_us_v2.py" --mode neg_weight --epochs 12 --warmup-epochs 2 --val-interval 2 --seed 42 --resume

run_stage "EXP-US-V2-003-BALANCED-SAMPLING" "${OUT_ROOT}/EXP-US-V2-003-BALANCED-SAMPLING/train.log" \
  "${WRAPPER}" python3 "${CODE}/train_us_v2.py" --mode balanced --epochs 12 --warmup-epochs 2 --val-interval 2 --seed 42 --resume

run_stage "EXP-US-V2-004-TVERSKY" "${OUT_ROOT}/EXP-US-V2-004-TVERSKY/train.log" \
  "${WRAPPER}" python3 "${CODE}/train_us_v2.py" --mode tversky --epochs 12 --warmup-epochs 2 --val-interval 2 --seed 42 --resume

run_stage "EXP-US-V2-005-COMBINED" "${OUT_ROOT}/EXP-US-V2-005-COMBINED/train.log" \
  "${WRAPPER}" python3 "${CODE}/train_us_v2.py" --mode combined --epochs 12 --warmup-epochs 2 --val-interval 2 --seed 42 --resume

if [ "${ALL_OK}" -eq 1 ]; then
  run_stage "STAGE_6_7_SELECT_AND_TEST" "${OUT_ROOT}/finalize_select_and_test.log" \
    "${WRAPPER}" python3 "${CODE}/finalize_us_v2_select_and_test.py"
else
  echo "[QUEUE $(date -Iseconds)] BLOCKED STAGE_6_7: One or more stages 001..005 failed; refusing to open test set." | tee -a "${QLOG}"
fi

echo "=== QUEUE_US_V2 FINISHED $(date -Iseconds) ALL_OK=${ALL_OK} ===" | tee -a "${QLOG}"
