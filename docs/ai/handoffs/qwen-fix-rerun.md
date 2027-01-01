# Qwen paper rerun

Last updated 2027-01-01. Branch: `sds`.

## Goal

Rerun the paper Qwen3.5 evaluations with the fixed thinking-budget code.
Keep the paper math prompts, answer format, 1024-token limit, and
512-token thinking budget. Publish finished runs under
`gs://levante-bench/results/v1_qwen_fix/`.

## Status

220 jobs were submitted on Sherlock, environment `56563936`, profile
`80gb`. Each job is one six-task replicate, batch size 1. Job IDs are in
`logs/qwen_fix_jobs_2026-12-31.tsv`.

217 of 220 jobs have finished with exit 0. Those runs were checked for
six task files and the expected item counts, staged in
`results/v1_qwen_fix/`, and copied to the bucket. Three Qwen3.5 27B
English jobs are still running: `57591011`, `57591140`, and `57591203`.
One earlier job, `57584844`, wrote two complete runs after a restart;
the later run was kept. Scores stay out of this file.

## Scope

Run counts match `results/v1`: 10 replicates, except 0.8B Spanish 11,
27B English 20, and 4B English 69. Same-different selection is not
included. German and Spanish use the letter format for 0.8B, 2B, and 4B.
`LEVANTE_MATH_FIXES=none` keeps the paper math prompts.

## How to check

```bash
python3 scripts/sherlock/launch.py status 57584351
python3 scripts/sherlock/launch.py fetch JOBID
```

Fetch copies land in `~/levante-sherlock-results/JOBID/`. A restarted job
may write `0002` instead of `0001`. Publish only a run folder that has
all six task files and the expected item counts.

From the repo root, `scripts/analysis/publish_qwen_fix.py` makes one
pass: it fetches newly finished jobs and copies complete runs to the
bucket. Run it again after the three remaining jobs finish.
