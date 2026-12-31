#!/bin/bash
set -u
cd "$(dirname "$0")/../.."
SNAP="${1:?snapshot}"
LOG=logs/submit_math_reruns.log
mkdir -p logs
: > "$LOG"
for yaml in configs/experiments/sherlock_math_rerun_*.yaml; do
  name=$(basename "$yaml")
  if [[ "$name" == "sherlock_math_rerun_internvl35_8b_en_egma-math.yaml" ]]; then
    continue
  fi
  echo "SUBMIT $name" | tee -a "$LOG"
  if python3 scripts/sherlock/launch.py eval --env 56563936 --version v1 --profile 80gb \
      --experiment "$name" --reuse "$SNAP" --submit >>"$LOG" 2>&1; then
    echo "OK $name" | tee -a "$LOG"
  else
    echo "FAIL $name" | tee -a "$LOG"
  fi
done
echo DONE | tee -a "$LOG"
