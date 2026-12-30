# Matrix reasoning with children's instructions

Last updated 2026-12-30. Branch: `sds`.

## Goal

See whether a model does better on matrix reasoning when its prompt starts with
the instructions children hear at the start of the task.

## Status

The first pilot has run and its results are on the workstation. The code changes
are **not committed**. No follow-up has been approved.

Results are unpublished, so they aren't in this file.

## The comparison

- **Model:** InternVL 3.5 8B with the single-letter answer format, as in its earlier runs.
- **Prompts:** the current one (`blank_option.default`), and the same one after the
  children's text (`blank_option.child_instructions`).
- **Runs:** 80 items, ten option orders per prompt, the same ten for both.
- **Job:** Sherlock 57513650, completed with exit 0.
- **Output:** `~/levante-sherlock-results/57513650/eval/{current,child_instructions}/`.

## Uncommitted changes for this task

| File | Change |
|---|---|
| `configs/prompts/matrix_reasoning.yaml` | New template; the default is unchanged |
| `configs/experiments/sherlock_matrix_child_instructions_internvl35_8b.yaml` | New experiment, marked with `git add -N` |
| `src/levante_bench/data/schema.py`, `config/tasks.py`, `tasks/matrix_reasoning.py` | `prompt_template_id` override, matrix reasoning only |
| `src/levante_bench/evaluation/runner.py` | Optional `run_seeds` list |
| `scripts/sherlock/compute.py` | Optional `prompt_variants`: runs each prompt in one job |

The checkout also has other uncommitted work that isn't part of this task: the
`scripts/analysis/plot_sds_*.R` edits, `scripts/sherlock/launch.py`, three staged
`sherlock_sds_*` experiments and `logs/sds_game_gemini.log`. Leave those out of
any commit.

## Checks run

- The default prompt is identical for all 80 items, and the new one only adds text before it.
- Local run of the whole job path with the 1B model: worked.
- Test suite: 150 passed, 3 failed. Those three [failed before this work](../troubleshooting.md#three-tests-fail).
- Pilot output: 20 runs of 80 answers, every answer readable, option orders identical across prompts.
- No tests were added for the new options.

## Open questions

- Would unrelated text of the same length have the same effect? That control was
  drafted but not run.
- Does the result hold for other models?
- Do the added instructions change which wrong answers the model picks?

## Next steps

1. Decide whether to run the control or another model. This needs the user's approval.
2. Compare the errors with children's.
3. If the options are worth keeping, add tests and commit only the files listed above.

To run it again, preview first and add `--submit` when it looks right:

```bash
python3 scripts/sherlock/launch.py eval --env 56563936 --version v1 --profile 80gb \
  --experiment sherlock_matrix_child_instructions_internvl35_8b.yaml
```

Read the [Sherlock skill](../../../.cursor/skills/sherlock/SKILL.md) before submitting,
and Sherlock's own policy at `/etc/agents/AGENTS.md` on the cluster.
