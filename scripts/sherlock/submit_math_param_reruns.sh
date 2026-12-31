#!/bin/bash
set -u
cd "$(dirname "$0")/../.."
SNAP="${1:?snapshot}"
LOG=logs/submit_math_param_reruns.log
mkdir -p logs
: > "$LOG"
jobs=(
  sherlock_math_rerun_internvl35_1b_en_egma-math.yaml
  sherlock_math_rerun_internvl35_1b_de_egma-math.yaml
  sherlock_math_rerun_internvl35_1b_es_egma-math.yaml
  sherlock_math_rerun_internvl35_2b_de_egma-math.yaml
  sherlock_math_rerun_internvl35_2b_es_egma-math.yaml
  sherlock_math_rerun_internvl35_4b_en_egma-math.yaml
  sherlock_math_rerun_internvl35_4b_de_egma-math.yaml
  sherlock_math_rerun_internvl35_4b_es_egma-math.yaml
  sherlock_math_rerun_internvl35_14b_en_egma-math.yaml
  sherlock_math_rerun_internvl35_14b_de_egma-math.yaml
  sherlock_math_rerun_internvl35_14b_es_egma-math.yaml
  sherlock_math_rerun_gemma4_e2b_de_egma-math.yaml
  sherlock_math_rerun_gemma4_e2b_es_egma-math.yaml
  sherlock_math_rerun_gemma4_e4b_de_egma-math.yaml
  sherlock_math_rerun_gemma4_e4b_es_egma-math.yaml
  sherlock_math_rerun_qwen35_08b_de_egma-math.yaml
  sherlock_math_rerun_qwen35_08b_es_egma-math.yaml
  sherlock_math_rerun_qwen35_2b_de_egma-math.yaml
  sherlock_math_rerun_qwen35_2b_es_egma-math.yaml
  sherlock_math_rerun_qwen35_4b_de_egma-math.yaml
  sherlock_math_rerun_qwen35_4b_es_egma-math.yaml
  sherlock_math_rerun_tinyllava_2b_en_egma-math.yaml
  sherlock_math_rerun_tinyllava_3b_en_egma-math.yaml
  sherlock_math_rerun_tinyllava_3b_de_egma-math.yaml
  sherlock_math_rerun_tinyllava_3b_es_egma-math.yaml
)
for name in "${jobs[@]}"; do
  echo "SUBMIT $name" | tee -a "$LOG"
  if python3 scripts/sherlock/launch.py eval --env 56563936 --version v1 --profile 80gb \
      --experiment "$name" --reuse "$SNAP" --submit >>"$LOG" 2>&1; then
    echo "OK $name" | tee -a "$LOG"
  else
    echo "FAIL $name" | tee -a "$LOG"
  fi
done
echo DONE | tee -a "$LOG"
