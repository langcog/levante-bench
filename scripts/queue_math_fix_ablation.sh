#!/bin/bash
set -u
WT="$HOME/levante/levante-bench-math-fixes"
cd "$WT"
export PYTHONPATH=src
LOG="$WT/logs/math_fix_ablation.log"
echo "WAIT for free 3090" | tee -a "$LOG"
while pgrep -f "sds_pairs.py run" >/dev/null || pgrep -f "levante_bench.cli" >/dev/null; do
  sleep 20
done
while pgrep -af "ministral --size" >/dev/null; do
  sleep 20
done
MEM=$(/usr/lib/wsl/lib/nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
while [ "${MEM:-99999}" -gt 1500 ]; do
  sleep 20
  MEM=$(/usr/lib/wsl/lib/nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
done
echo "GPU free; starting smoke" | tee -a "$LOG"
if .venv/bin/python scripts/analysis/math_fix_ablation.py --smoke --condition en:none --condition en:all >>"$LOG" 2>&1; then
  echo "SMOKE_OK" | tee -a "$LOG"
else
  echo "SMOKE_FAIL" | tee -a "$LOG"
  exit 1
fi
echo "START full ablation" | tee -a "$LOG"
if .venv/bin/python scripts/analysis/math_fix_ablation.py >>"$LOG" 2>&1; then
  echo "FULL_OK" | tee -a "$LOG"
else
  echo "FULL_FAIL" | tee -a "$LOG"
  exit 1
fi
