#!/bin/bash
set -u
cd "$(dirname "$0")/../.."
LOG=logs/submit_math_baseline.log
mkdir -p logs
: > "$LOG"
mapfile -t jobs < <(printf '%s\n' configs/experiments/sherlock_math_rerun_baseline_*.yaml | xargs -n1 basename | sort)
reuse=""
for name in "${jobs[@]}"; do
  echo "SUBMIT $name" | tee -a "$LOG"
  if [[ -z "$reuse" ]]; then
    out=$(python3 scripts/sherlock/launch.py eval --env 56563936 --version v1 --profile 80gb \
      --experiment "$name" --submit 2>&1) || {
      echo "$out" | tee -a "$LOG"
      echo "FAILED $name" | tee -a "$LOG"
      exit 1
    }
  else
    out=$(python3 scripts/sherlock/launch.py eval --env 56563936 --version v1 --profile 80gb \
      --experiment "$name" --reuse "$reuse" --submit 2>&1) || {
      echo "$out" | tee -a "$LOG"
      echo "FAILED $name" | tee -a "$LOG"
      exit 1
    }
  fi
  echo "$out" >> "$LOG"
  snap=$(printf '%s\n' "$out" | sed -n 's|.*/\(run\.[A-Za-z0-9][A-Za-z0-9]*\)$|\1|p' | tail -n 1)
  job=$(printf '%s\n' "$out" | awk '/^[0-9]+$/{print; exit}')
  if [[ -z "$job" ]]; then
    echo "$out" | tee -a "$LOG"
    echo "FAILED parse $name" | tee -a "$LOG"
    exit 1
  fi
  if [[ -z "$reuse" && -n "$snap" ]]; then
    reuse="$snap"
  fi
  echo "$job $name ${reuse:-none}" | tee -a "$LOG"
done
echo "DONE ${#jobs[@]} reuse ${reuse:-none}" | tee -a "$LOG"
