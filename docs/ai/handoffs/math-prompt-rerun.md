# Math prompt rerun

Last updated 2026-12-31. Branch: `sds`. Parameter-matched math reruns
submitted the same day. The two jobs that were still running have since
finished.

## Goal

Rerun `egma-math` with the merged math prompt fixes, keeping the new outputs
apart from the current `results/v1` baselines so the two can be compared.

## Status

The first GPU math rerun finished except Molmo2 7B, which failed because
`einops` is missing from environment `56563936`. That comparison mixed
prompt changes with run-setting changes, so 26 jobs were resubmitted on
2026-12-31 with the paper baseline format and token limit restored.
Snapshot `run.hg5VtJUeF6`, environment `56563936`, profile `80gb`.
Jobs `57575472` through `57575943`. Twenty-four finished with exit 0 and
were fetched. `gs://levante-bench/results/v1_math_fix/` now holds 69
runs whose `use_json_format` and `max_new_tokens` match the paper
baselines. InternVL 2B German `57575515` and Qwen 3.5 4B Spanish
`57575854` later finished with COMPLETED and exit 0. They have not been
fetched or republished in this check. The mismatched folders stay off
the bucket. English Figure 2 and
Figure 4 were replotted from the completed English runs:
`results/math_new_prompts/math_figure2.png` and
`results/math_new_prompts/math_figure4_compare.png`.
Scores stay out of this file.

**InternVL 2B, started 2026-12-31 on decimate** (tmux `mathfix`): a baseline
plus 10 random runs in each language, from
`scripts/run_math_fix_internvl35_2b_3090.sh`. Output is
`results/v1_math_fix_runs/v1/` there; logs are
`logs/math_fix_internvl35_2b_{de,es,en}.log`. Next: check for unreadable
answers, copy to
`results/v1-1/v1_math_fix/internvl35-2B*/{baseline,0001..0010}`, replacing the
single run in each, then upload. The local
`v1_math_fix/internvl35-2B-de/0001` is a mismatched 128-token run; it is not in
the bucket. Leave `results/v1` unchanged. Every other model still has one true-random run, stored as `0001`.
Those solo runs are not baselines. Fixed-order math baselines and ten
additional random runs were submitted on 2026-12-31. InternVL 2B stays
on the Decimate `mathfix` job, which already writes a fixed-order
baseline plus random runs.

## Scope

One true-random math run per model and language that already has a `results/v1`
math baseline:

- Sherlock, 80 GB profile, environment `56563936`: Gemma 4 E2B/E4B/26B/31B,
  InternVL 3.5 1B–38B, Qwen3.5 0.8B–27B, Ministral 3B/8B/14B, SmolVLM2
  256M/500M/2.2B, TinyLLaVA 3.1B, plus TinyLLaVA 2.4B and Molmo2 O-7B in
  English only. English, German, and Spanish where those baselines exist.
  68 jobs, `57534364` through `57537887`.
- Local Gemini, output under `results/math_new_prompts/v1/`: `gemini_pro` in
  English, German, and Spanish, and `gemini3_flash` in English.

GPT models were not included. Baseline folders were left in `results/v1`.

The 26 replacement jobs restore baseline settings:

- InternVL 3.5 1B, 2B, 4B, 14B English: JSON, 1024 tokens.
- InternVL 3.5 1B, 2B, 4B, 14B German and Spanish: letter format, 1024 tokens.
- Gemma 4 E2B and E4B German and Spanish: letter format.
- Qwen 3.5 0.8B, 2B, 4B German and Spanish: letter format.
- TinyLLaVA 2.4B English and 3.1B English, German, Spanish: letter format.

InternVL 3.5 8B already matched its letter-format, 128-token baseline.

## How to check

```bash
python3 scripts/sherlock/launch.py status 57575472
python3 scripts/sherlock/launch.py fetch JOBID
```

Sherlock copies land in `~/levante-sherlock-results/JOBID/`. Gemini summaries
are under `results/math_new_prompts/v1/`. `gemini_pro/0001` is an incomplete
first attempt; use `0002` for the English Gemini Pro rerun.

## Uncommitted files

| File | Change |
|---|---|
| `configs/experiments/sherlock_math_rerun_*_egma-math.yaml` | One math job per GPU model and language |
| `configs/experiments/math_rerun_gemini_{en,de,es}.yaml` | Local Gemini math reruns |
| `scripts/sherlock/launch.py` | Time and RAM for `sherlock_math_rerun_*` jobs |
| `scripts/analysis/compare_math_prompt_rerun.py` | Compare fetched reruns with `results/v1` |
| `scripts/analysis/plot_math_figure2_rerun.R` | Recreate the Figure 2 math panel from the new runs |
| `scripts/analysis/plot_math_figure4_compare.R` | Recalculate the Figure 4 math panel beside the current one |
