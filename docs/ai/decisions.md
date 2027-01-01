# Decisions

Only decisions with a source. "Rationale: not recorded" means exactly that;
please don't fill it in by guessing from the code.

## Prompts and scoring

**One default prompt per task for every model.**
Rationale: the best prompt varied by model family and size, and a minimal prompt
with JSON output had competitive worst-case accuracy.
Source: section 5 and Appendix A of the paper, [arXiv 2606.05497](https://arxiv.org/abs/2606.05497).

**Some models get a plain single-letter format instead of JSON** (`use_json_format: false`).
Rationale: very small models copy the JSON placeholders instead of filling them in.
Source: [prompting_and_parsing.md](../prompting_and_parsing.md). Some larger models
also use it, for example InternVL 3.5 8B in `configs/experiments/internvl35_8b_multirun.yaml`;
rationale for those: not recorded.

**Option-by-option scoring doesn't show image filenames to the model.**
Rationale: a filename can name the answer.
Source: comment in `src/levante_bench/models/base.py`, commit `f91e441`.

**A leading "B)" counts as the answer unless other options are listed the same way** (2026-12-30).
Rationale: a stray final letter was overriding it. The rule doesn't cover "B." or
"B:", because in saved runs the real answer sometimes follows those.
Source: conversation, commit `bf4f4f7` on `sds`, `48102c5` on `main`.

**New prompt wordings are opt-in, and the current prompt stays the default** (2026-12-30).
Rationale: existing results stay reproducible.
Source: conversation. See the [handoff](handoffs/matrix-reasoning-child-instructions.md).

**Stories with scene pictures is a separate task, `theory-of-mind-images`** (2026-12-31).
Rationale: the paper Stories run stays reproducible, and the new path can send the
scene pictures children see.
Source: conversation.

**Prompt comparisons use the same option orders for each prompt** (2026-12-30).
Rationale: the prompt is then the only difference between runs.
Source: conversation; `run_seeds` in `src/levante_bench/evaluation/runner.py` (uncommitted).

## Data

**Public analyses default to Redivis pilots v3.0, stored locally as `v3`.**
Rationale: it is the latest public release. The unified dataset is refreshed more
often and is the default for internal QA.
Source: [releases.md](../releases.md).

**`v1` means what the paper used. Everything newer goes in `v1-1`.** Change `v1`
only where it differs from the paper. Applies to results and children's data.
`v1-1` also has copies of paper runs, so analyses read each model folder from
`results/v1-1/v1/` if it is there and from `results/v1/` otherwise. Never pool both.
Decided by David, 2026-12-31. See [v1-1](handoffs/v1-1-known-good.md).

**All math in `v1-1` uses the new math prompts.** `v1` keeps the paper's prompts.
Old math is replaced as each model and language finishes its reruns. Exceptions: GPT 5.3,
GPT 5.5, Molmo2 and TinyLLaVA 2.4B keep old-prompt math, marked as such. Gemini 2.5
Pro is omitted from `v1-1`; its paper runs stay in `results/v1`. Flash is kept only
as `gemini_3_flash_preview`. Decided by David, 2026-12-31; 2.5 Pro folders removed
2027-01-01.
Progress: [v1-1](handoffs/v1-1-known-good.md#math-prompts).

**`data/responses/v1/` is frozen**, and the download script refuses to overwrite it.
Rationale: not recorded. Source: [releases.md](../releases.md). One exception,
2026-12-31: the vocabulary model was replaced to match the paper
([troubleshooting](troubleshooting.md)).

**`shared/persona/` is the only source for the child persona.** levante-qa copies it.
Rationale: the trial data and the generator are in this repo.
Source: [shared/persona/README.md](../../shared/persona/README.md).

**Code is MIT; benchmark data is noncommercial** unless a file says otherwise.
Rationale: not recorded here. Source: [README](../../README.md#licensing).

## Where things run

**Models that fit in 24 GB run on the local RTX 3090. Sherlock is for larger models.**
Rationale: not recorded.
Source: [Sherlock rule](../../.cursor/rules/sherlock.mdc) and [runbook](../../scripts/sherlock/README.md).
One-off exception on 2026-12-30: an 8B pilot went to Sherlock because the 3090 was busy (conversation).

**Long Sherlock evaluations run one task per job.**
Rationale: short requests can start sooner, and an interrupted job loses only one task.
Source: comment in `scripts/sherlock/launch.py`.

**Sherlock uses torch 2.6.0 with CUDA 12.4.**
Rationale: newer wheels need a newer system library or driver than its nodes have.
Source: [runbook, dependencies](../../scripts/sherlock/README.md#dependencies-and-validation).

**Marlowe evaluations always go through Slurm**, never directly on a login node.
Rationale: not recorded. Source: [Marlowe rule](../../.cursor/rules/marlowe-slurm-execution.mdc).

**Aquila has its own virtual environment.**
Rationale: its dependencies conflict with the main models'.
Source: [environment-split.md](../environment-split.md).

## Documentation

**Paper-revision findings stay in a private, git-ignored notebook.**
Rationale: this repo is public, and the notebook holds reviewer comments and unpublished plans.
Source: [paper-notebook skill](../../.cursor/skills/paper-notebook/SKILL.md).

## Template

```markdown
**The decision, in one sentence** (date).
Rationale: the reason given, or "not recorded".
Source: file, commit, or "conversation".
```
