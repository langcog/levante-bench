# Stories with scene pictures

Last updated 2026-12-31. Branch: `sds`.

## Goal

Run Stories with the scene pictures children see. Keep the paper
`theory-of-mind` path unchanged.

## Status

The new task, prompt, and adapter are in the working tree and marked with
`git add -N`. They are not committed.

Sherlock job `57579729` finished with COMPLETED and exit 0. One English
Qwen3.5 9B run, environment `56563936`, snapshot `run.fhuJE91eba`, profile
`80gb`. Fetched to `~/levante-sherlock-results/57579729/`. All 37 answers
parsed.

A same-seed follow-up finished as job `57581871` with COMPLETED and exit 0:
English Qwen3.5 9B, paper option-order seeds, snapshot `run.Dp5OWyAA9p`,
same environment and profile. Fetched to `~/levante-sherlock-results/57581871/`.
Owners preempted the job twice. Match finished runs by `run_seed`, not folder
number. Results are unpublished, so scores stay out of this file.

## What changed

| File | Change |
|---|---|
| `configs/tasks/theory_of_mind_images.yaml` | New task `theory-of-mind-images` |
| `configs/prompts/theory_of_mind_images.yaml` | Scene-interleaved prompt and answer prefixes |
| `src/levante_bench/tasks/theory_of_mind_images.py` | Adapter that sends scene pictures, then answer pictures |
| `src/levante_bench/tasks/__init__.py` | Registers the new task |
| `configs/experiments/sherlock_qwen35_9b_en_theory-of-mind-images.yaml` | One English 9B run |
| `configs/experiments/sherlock_qwen35_9b_en_theory-of-mind-images_paperseeds.yaml` | Ten runs with the paper option-order seeds |
| `scripts/sherlock/launch.py` | Uploads the Stories item bank for this task |
| `tests/test_theory_of_mind_images.py` | Checks the paper path and the new path |

The paper adapter still sends only the answer pictures. Verified on 2026-12-31:
37 trials, empty `context_image_paths`, option images present.

## Checks run

- `tests/test_theory_of_mind_images.py`: 4 passed
- First new trial: scenes `1a`, `1b`, `1c`, then answer pictures; prompt uses
  `<image0>` so option tokens stay aligned
- Sherlock preview included the new source files, the Stories item bank, and
  `data/assets/v1/visual/theory-of-mind/`

## Next steps

1. Another model would still be needed before treating this as a paper result.
2. Commit only if asked, and leave unrelated math-rerun files out.
