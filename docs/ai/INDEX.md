# Shared project context for agents

Start here. These files carry knowledge between agent sessions: how the repo
fits together, what was decided, what broke and why, and what is in progress.
They link to the existing docs and do not replace them. If a doc and the code
disagree, trust the code and note the conflict in
[troubleshooting.md](troubleshooting.md).

**This repo is public, and these files are not git-ignored.** Keep out secrets,
participant data, reviewer comments, revision plans and unpublished results.
Paper-revision findings go in the private notebook described in the
[paper-notebook skill](../../.cursor/skills/paper-notebook/SKILL.md).

## Project in brief

LEVANTE-bench runs vision-language models on children's cognitive tasks and
compares their answers with children's data. Python runs the models. R downloads
the children's data and does the statistical comparison. A small Vercel
dashboard shows results. See the [README](../../README.md).

## Shared documents

- [architecture.md](architecture.md): components, data flow, verified commands
- [decisions.md](decisions.md): decisions with their sources
- [troubleshooting.md](troubleshooting.md): known problems, including out-of-date paths in older docs
- [handoffs/](handoffs/): one file per active task
  - [Matrix reasoning with children's instructions](handoffs/matrix-reasoning-child-instructions.md)
  - [Math prompt rerun](handoffs/math-prompt-rerun.md)
  - [Stories with scene pictures](handoffs/stories-scene-images.md)
  - [Qwen paper rerun](handoffs/qwen-fix-rerun.md)
  - [Curated results/v1-1](handoffs/v1-1-known-good.md)
  - [Preprint addendum](handoffs/preprint-addendum.md)

## Where to look

| Task | Start with |
|---|---|
| Change a prompt | `configs/prompts/`, `src/levante_bench/prompts/rendering.py`, [prompting doc](../prompting_and_parsing.md) |
| Change answer parsing or scoring | `src/levante_bench/models/base.py`, `tests/test_parsing_logic.py`, `tests/test_parsing_fuzz.py` |
| Add a model | [adding_models.md](../adding_models.md), `configs/models/`, `src/levante_bench/models/` |
| Add a task | [adding_tasks.md](../adding_tasks.md), `configs/tasks/`, `src/levante_bench/tasks/` |
| Run an experiment | `run_experiment.sh`, `configs/experiments/` |
| Run on Sherlock | [Sherlock runbook](../../scripts/sherlock/README.md) and [skill](../../.cursor/skills/sherlock/SKILL.md) |
| Run on Marlowe | [Slurm launchers](../../scripts/slurm/README.md) |
| Get data, or check versions | [releases.md](../releases.md), [data_schema.md](../data_schema.md) |
| Compare with children | [comparison/README.md](../../comparison/README.md) |
| Analyse or plot results | `scripts/analysis/`, [scripts index](../../scripts/README_SCRIPTS.md) |
| Same-different pair matching | `scripts/analysis/sds_pairs.py` |
| Use the models from another repo | [runtime_exports.md](../runtime_exports.md) |
| Dashboard | `api/`, `public/`, `vercel.json`, [README section](../../README.md#web-results-dashboard-vercel) |
| Dataset metadata | [datasets/README.md](../../datasets/README.md), [README_CROISSANT.md](../../README_CROISSANT.md) |
| Keys and credentials | [secrets_setup.md](../secrets_setup.md) |
