#!/usr/bin/env bash
# InternVL3.5 2B math with the fixed prompts: one baseline (fixed option order)
# plus 10 random-order runs in English, German and Spanish.
#
# Settings match the paper's English runs: 1,024 new tokens. The paper's German
# and Spanish runs stopped at 128 tokens, which cut off most answers.
# English asks for JSON and German/Spanish for a letter, as in the paper.
#
# Output: results/v1_math_fix_runs/v1/internvl35-2B[-de|-es]/ (baseline files at
# the top, random runs in 0001..0010). Once checked, copy to
# results/v1-1/v1_math_fix/. Don't add them to results/v1.
#
# Usage, from the repo root: bash scripts/run_math_fix_internvl35_2b_3090.sh

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

OUT=results/v1_math_fix_runs
if [[ -e "$OUT/v1" ]]; then
  echo "$OUT/v1 already exists; move it aside first." >&2
  exit 1
fi

run() { # language, json, random order, number of runs
  echo "=== $1 random=$3 runs=$4 $(date '+%F %T')"
  bash run_experiment.sh configs/experiments/internvl35_2b.yaml \
    "models=[{name: internvl35, size: 2B, dtype: bfloat16, attn_implementation: sdpa, max_new_tokens: 1024, use_json_format: $2}]" \
    "tasks=[egma-math]" \
    "task_overrides={__all__: {prompt_language: $1}}" \
    "version=v1" "output_dir=$OUT" "device=cuda" "batch_size=1" \
    "num_runs=$4" "true_random_option_order=$3" "slurm_run_label=false"
}

language() { # language, json
  run "$1" "$2" false 1
  run "$1" "$2" true 10
  echo "DONE_$1 $(date '+%F %T')"
}

# One process per language: each needs about 6 GB and leaves the GPU half idle.
# Batching would be faster still, but padding can change the answers.
mkdir -p logs
pids=()
for spec in "de false" "es false" "en true"; do
  read -r lang json <<<"$spec"
  language "$lang" "$json" >"logs/math_fix_internvl35_2b_$lang.log" 2>&1 &
  pids+=($!)
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
echo "ALL_DONE status=$status $(date '+%F %T')"
exit "$status"
