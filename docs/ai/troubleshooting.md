# Troubleshooting

Checked on 2026-12-31 unless noted. Problems with their own guide:
[Aquila](../aquila-intermediate-runbook.md#5-known-issues-and-fixes),
[Sherlock scheduling and recovery](../../scripts/sherlock/README.md#scheduling-and-recovery),
[gcloud sign-in on WSL](../../.cursor/rules/gcloud-wsl-auth.mdc).

## Tests

### Three tests fail

- **Symptom:** these fail on a clean copy of `sds` at `3d19be1`, and still do:
  - `test_asset_version_resolution.py::test_detect_latest_bucket_version_prefers_v1_for_non_date_prefixes`
  - `test_prompt_templates.py::test_vocab_dataset_uses_central_localized_frame_and_item_phrase`
  - `test_prompt_templates.py::test_theory_of_mind_uses_itembank_translation_with_central_answer_suffix`
- **Cause, not verified:** the first expects `v1` to be chosen, but the code raises an
  error when it finds both `pilot` and `v1`. The other two expect Spanish wording that
  differs from what is now rendered.
- **Solution:** none yet. Don't count these as new failures.

### A randomised test fails in the checkout but passes in a clean copy

- **Symptom:** a test in `tests/test_parsing_fuzz.py` failed every time in the repo and
  passed ten out of ten times in a fresh copy of the same code.
- **Cause, verified:** Hypothesis saves failing examples in `.hypothesis/` and replays
  them. Copying that folder into the clean copy made it fail there too.
- **Solution:** treat it as a real bug found earlier, not as a flaky test.

## Answer parsing

### "B) ?a" was read as A (fixed)

- **Cause, verified:** the check for a lone final letter ran before the check for a
  leading answer.
- **Rejected approach:** always trusting the first letter. Saved answers such as
  `D.\nassistant\nA` and lists such as `A) red. B) blue. C` need the last one.
- **Solution:** commit `bf4f4f7` (`48102c5` on `main`).
- **Verification:** parser tests pass, and none of 1,161,053 saved answers changed.

### Preempted multi-run evals can shift `run_seeds`

- **Symptom:** a ten-run job with `run_seeds` finishes with folders `0001`
  through `0011`, and folder `0001` has metadata but no task CSV.
- **Cause, verified 2026-12-31 on Sherlock job `57581871`:** owners preempted
  the job after `0001` had a folder. On restart, `_next_run_index` started at
  `0002`, then `run_eval` still requested `num_runs` more runs. Seed lookup
  uses `run_index - start_run_index`, so later folders received the earlier
  seeds.
- **Solution:** match finished runs by `metadata.json` `run_seed`, and ignore
  incomplete folders. Do not compare by folder number after a preemption.

### Stories corpus reuses three item UIDs

- **Symptom:** a scene-image adapter keyed only by `item_uid` misses
  `tom_moral_reasoning_reality_check_2`, `tom_second_order_false_belief_1_`,
  and `tom_second_order_false_belief_2_`.
- **Cause, verified 2026-12-31:** `theory-of-mind-item-bank.csv` repeats
  `tom_moral_reasoning_reality_check`, `tom_second_order_false_belief_1`, and
  `tom_second_order_false_belief_2`. The manifest adds a suffix. The paper
  adapter falls back to `full_prompt` when the UID is missing.
- **Solution:** `theory_of_mind_images.py` matches leftover rows by question
  text, scene name, and answer.

### Option-order seeds aren't in the task CSV

- **Symptom:** `KeyError: 'option_order_seed'` when reading a task CSV.
- **Solution:** read them from `cache/responses.json` in the same run folder. The run's
  own seed is in `metadata.json`.

## Commands and paths in older docs

### `run-benchmark` and `run-workflow` point to missing scripts

- **Cause, verified by reading the code:** `src/levante_bench/cli_workflows.py` calls
  `scripts/run_benchmark_v1.py`, `scripts/run_smolvlmv2_*_eval.py`,
  `scripts/run_tom_modal_eval.py` and `scripts/run_tom_robustness.py`. None are in this
  checkout. The commands themselves weren't run.
- **Also affected:** [benchmark_v1.md](../benchmark_v1.md) describes a protocol built on them.
- **Solution:** use `run-eval` or an experiment file.

### Documented files that moved or are missing

| Documented path | Now |
|---|---|
| `scripts/download_levante_assets.py`, `scripts/download_levante_data.R`, `scripts/migrate_assets_to_versioned_bucket.py`, `scripts/validate_all.sh`, `scripts/validate_r.sh` | `scripts/data_prep/` |
| `scripts/plot_results.py`, `scripts/list_benchmark_results.py`, `scripts/build_model_comparison_report.py` | `scripts/analysis/` |
| `scripts/README.md` | `scripts/README_SCRIPTS.md` |
| `configs/experiments/experiment.yaml`, `configs/experiments/aquila_vl.yaml` | Missing. Pick another file in `configs/experiments/` |
| `scripts/build_math_prompts.py` | Missing |

### `scripts/data_prep/validate_all.sh` runs from the wrong folder

- **Cause, verified by reading the script:** it sets the project root to its parent
  folder, which became `scripts/` when it moved. `validate_r.sh` does the same.
- **Solution:** run pytest and ruff directly ([commands](architecture.md#commands)).

### Docs that disagree with the code

| Topic | Doc says | Code says |
|---|---|---|
| Assets bucket | `levante-assets-prod` ([releases.md](../releases.md)) | `levante-bench/corpus_data` (`config/defaults.py`) |
| Default asset version | Today's date ([releases.md](../releases.md)) | `v1` (`download_levante_assets.py`) |
| Default children's data version | `v1` ([README](../../README.md)) | `v3` (`download_levante_data.R`) |
| JSON answer format | Instruction after the prompt only ([prompting doc](../prompting_and_parsing.md)) | Also before it (`LABEL_FORMAT_PREFIX` in `models/base.py`) |
| Synthetic vocabulary | Not on `main` ([synthetic_vocab.md](../synthetic_vocab.md)) | Its loader and config are on `main`; the rest wasn't checked |

## Qwen3.5 generation

### Batched Qwen3.5 runs skip the thinking budget

- **Symptom:** most saved answers from a Qwen3.5 run have no
  "Considering the limited time by the user" sentence, and the thinking
  trace is still in `generated_text`. A few rows, often the last item of
  an odd-length task, do show the sentence.
- **Cause, verified 2026-12-31:** `evaluate_trials_batch` in
  `src/levante_bench/models/qwen35.py` applied the thinking budget only
  when the batch contained one trial. A batch of two or more called
  `generate` with `max_new_tokens` and no budget. The paper Qwen3.5 4B
  runs used batch size 2. The other sizes used batch size 1, so every
  answer took the budget path.
- **Solution, 2026-12-31:** when `thinking_budget` is on,
  `evaluate_trials_batch` now runs each trial through `evaluate_trial`,
  which applies the budget. `configs/experiments/qwen35_4b.yaml` uses
  `batch_size: 1`.

## Gemini

### `gemini_pro` runs are really Gemini 3 Flash

- **Symptom:** `gemini_pro` runs made since May 2026 behave like Gemini 3 Flash.
- **Cause, verified 2026-12-31:** `af979fb` (2026-05-04) changed `hf_name` in
  `configs/models/gemini_pro.yaml` from `gemini-2.5-pro` to `gemini-3-flash-preview`.
  `metadata.json` records only the config name. The paper's `gemini_pro` runs finished
  before the change. The math reruns of 2026-12-30 and 12-31 came after it.
- **Solution:** treat later `gemini_pro` output as Flash. Don't rerun 2.5 Pro with
  `gemini25_pro.yaml`: Google shut it down on 2026-12-01 and
  [sends those requests to Gemini 3.8 Flash](https://ai.google.dev/gemini-api/docs/deprecations)
  without an error. Leave `gemini_pro.yaml` alone until the running math job ends.

## Children's data

### `v1` vocabulary item values come from the Spanish model

- **Symptom:** local `data/responses/v1/irt_models/vocab*` covers only the
  Colombia site, so vocabulary results from `analyses.qmd` don't match the paper.
- **Cause, verified 2026-12-31:** `irt_model_mapping.csv` named the Spanish model
  until `3996157` (2026-05-01). `download_levante_data.R` kept any existing
  `vocab.rds`, so the correction never reached `v1`. The other five model files
  are identical in `v1` and `v2`. The paper's Figure 4 used the English model.
- **Solution:** the script now writes `<task>.rds.source` and downloads again
  when the source differs or is missing. The six affected `v1` files on the WSL
  workstation were replaced on 2026-12-31 using the model from `v2`; the old ones
  are in `data/responses/v1_spanish_vocab_backup/`. Other machines may still have
  the Spanish model. The public
  `responses_manifests/v1/manifests/responses_by_ability_all.parquet` was
  corrected the same day; only its vocabulary rows changed.

## Sherlock

### Math rerun copied InternVL 8B settings onto other models

- **Symptom:** InternVL 3.5 2B math accuracy dropped and the Figure 4
  correlation jumped after the prompt-fix rerun.
- **Cause, verified 2026-12-31:** the rerun YAMLs copied InternVL 8B's
  letter format and 128-token cap onto InternVL 1B, 2B, 4B and 14B.
  Several German and Spanish baselines also used the letter instruction,
  while those reruns asked for JSON. Baseline metadata often omits
  `use_json_format`; the saved answers and thinking traces show the format.
- **Solution:** match each model's baseline `use_json_format` and
  `max_new_tokens` before treating a prompt comparison as prompt-only.

### InternVL 2B German and Spanish math answers are unreadable

- **Symptom:** most reasoning answers in the pre-June 2026 runs
  `results/v1/internvl35-2B-{de,es}/0002`–`0011` have no readable label.
- **Cause, verified 2026-12-31:** those runs stopped at about 128 tokens
  (counted with the model's tokenizer), before the answer. `metadata.json`
  doesn't record the limit. Later runs in the same folders used 1,024.
- **Solution:** don't average the two sets. Leave `results/v1` alone and use
  `scripts/run_math_fix_internvl35_2b_3090.sh`, which also has the fixed prompts.

### A finished SDS job fails while counting answers

- **Symptom:** job `57602208` wrote all 900 Qwen3.5 27B SDS answers, then
  exited 1 with `UnicodeDecodeError: 'ascii' codec can't decode byte 0xe2`.
- **Cause, verified 2027-01-01:** `scripts/sherlock/compute.py` opened the
  result CSV with the job's default encoding. On Sherlock that was ASCII.
  `sds_pairs.py` writes UTF-8, and two saved responses contained an em dash.
- **Solution:** open the Sherlock result CSVs as UTF-8. The completed
  `57602208` CSV is usable; that job does not need a rerun.
- **Verification:** fetched `~/levante-sherlock-results/57602208/sds_pairs.csv`
  and read 900 UTF-8 rows, 30 boards, orders 0–9.

### A new experiment file is rejected as untracked

- **Symptom:** `specify a tracked --experiment FILE.yaml`.
- **Cause:** the launcher only sends files Git knows about.
- **Solution:** `git add -N FILE` is enough. It doesn't stage the contents.

## Agent tools on the WSL workstation

### Commands fail with `spawn .../cursorsandbox ENOENT`

- **Symptom:** the message suggests the working folder is missing, but it exists.
- **Cause, likely:** a helper program is missing from the editor's server install. The
  search tool failed the same way, on its `rg` program.
- **Solution:** run the command outside the sandbox, with the user's approval.

## Template

```markdown
### Symptom in a few words

- **Symptom:**
- **Cause:** say whether it was verified
- **Tried without success:**
- **Solution:**
- **Verification:** what was run, and when
```
