# Scripts Index

This directory contains data acquisition, benchmark pipelines, analysis utilities, and validation helpers.

## Core data and benchmark pipelines

- `download_levante_data.R`
  - **Purpose:** download Redivis trials + IRT assets; build response summaries
  - **Inputs:** `--version` (default: `v3` for Redivis pilots v3.0; `--dataset levante_data_latest:e9pf:v1_2` lands in local `v2`; refuses writing current pulls into local `v1`), `--irt-dataset`, `--irt-table`, optional `--no-write-split-manifests`
  - **Outputs:** `data/responses/<version>/...` (trials, IRT files, responses_by_ability), split manifests under `data/responses/<version>/manifests/` (Parquet primary with CSV fallback), `SOURCE.json`, and `SHA256SUMS.txt`
  - **Example:** `Rscript scripts/data_prep/download_levante_data.R --version v3`
- `data_prep/download_levante_assets.py`
  - **Purpose:** download corpus + visual assets from the LEVANTE bucket
  - **Inputs:** `--version` (default when unset: `LEVANTE_DATA_VERSION` if set, else `v1`), `--workers`, optional `--no-write-split-manifests`
  - **Outputs:** `data/assets/<version>/...`, `item_uid_index.json`, and split manifests under `data/assets/<version>/manifests/` (Parquet primary with CSV fallback)
  - **Example:** `python scripts/data_prep/download_levante_assets.py --version v1 --workers 24`
- `data_prep/update_croissant_checksums.py`
  - **Purpose:** recompute and update `sha256` values for Croissant `distribution` entries
  - **Inputs:** `--croissant-json`, optional `--check` (no write; exits non-zero if stale)
  - **Outputs:** updated Croissant JSON-LD checksums (or check-only status)
  - **Example:** `python scripts/data_prep/update_croissant_checksums.py --croissant-json datasets/v1/levante_v1.croissant.json`
- `data_prep/audit_croissant_sync.py`
  - **Purpose:** verify embedded Croissant checksums match **local** mirrors and **remote** `contentUrl` bytes (public HTTPS)
  - **Inputs:** `--croissant-json`, `--repo-root`, optional `--skip-remote`
  - **Outputs:** printed per-file diff report; exit `0` if all match
  - **Example:** `python scripts/data_prep/audit_croissant_sync.py`
- `data_prep/publish_assets_manifests_to_bucket.py`
  - **Purpose:** publish assets manifest + split manifests (+ checksum sidecar) to bucket paths referenced by Croissant
  - **Inputs:** `--version`, `--bucket-url`, optional `--dry-run`
  - **Outputs:** uploads to `gs://<bucket>/<root>/<version>/manifest.csv` and `.../manifests/`
  - **Example:** `python scripts/data_prep/publish_assets_manifests_to_bucket.py --version v1 --bucket-url https://storage.googleapis.com/levante-bench/corpus_data`
- `migrate_assets_to_versioned_bucket.py`
  - **Purpose:** copy corpus/visual/manifest from source bucket into versioned destination prefix
  - **Inputs:** `--version`, `--dest-bucket`, optional `--dest-root-prefix` (default `corpus_data`), optional `--task`, `--dry-run`
  - **Outputs:** `gs://<dest-bucket>/<dest-root-prefix>/<version>/...` including `manifest.csv` and `translations/item-bank-translations.csv` when present
  - **Example:** `python scripts/migrate_assets_to_versioned_bucket.py --version 2026-03-24 --dest-bucket gs://levante-bench --dest-root-prefix corpus_data --dry-run`
- `download_results_from_drive.py`
  - **Purpose:** download shared benchmark result folders from Google Drive
  - **Inputs:** `--folder-url`, `--output-dir`
  - **Outputs:** synced folders under `results/`
  - **Example:** `python scripts/download_results_from_drive.py --output-dir results`
- `download_results_from_bucket.py`
  - **Purpose:** sync benchmark results from `gs://...` bucket prefix into local `results/`
  - **Inputs:** `--bucket-results-url`, `--output-dir`
  - **Outputs:** local synced results tree
  - **Example:** `python scripts/analysis/download_results_from_bucket.py --bucket-results-url gs://levante-bench/results --output-dir results`
- `upload_results_to_drive.py`
  - **Purpose:** sync local `results/` to a mounted Google Drive folder (e.g., `s:` mount)
  - **Inputs:** `--results-dir`, required `--drive-dir`, optional `--delete`
  - **Outputs:** synced files in destination drive folder
  - **Example:** `python scripts/analysis/upload_results_to_drive.py --results-dir results --drive-dir /mnt/s/levante/results`
- `upload_results_to_drive_folder_id.py`
  - **Purpose:** sync local `results/` to an exact Google Drive folder ID via `rclone` (avoids mount path ambiguity)
  - **Inputs:** `--results-dir`, required `--folder-id-or-url`, optional `--remote`, optional `--remote-path`, optional `--delete`
  - **Outputs:** synced files in the specified Drive folder
  - **Example:** `python scripts/analysis/upload_results_to_drive_folder_id.py --results-dir results/v1 --folder-id-or-url https://drive.google.com/drive/folders/1NwlA8huu9GoXuwUnq0TQI6MwPCaX779C --remote gdrive`
- `publish_results_from_drive_to_bucket.py`
  - **Purpose:** end-to-end publish pipeline (Drive -> local staging -> comparison report -> `gs://levante-bench/results`)
  - **Inputs:** `--folder-url`, `--bucket-results-url`, `--staging-dir`, optional `--remaining-ok`, optional `--skip-download`, optional `--min-summary-files`, optional `--fallback-results-root`
  - **Outputs:** synced benchmark results + `model-comparison-report.json` in bucket prefix; report cache-control set to no-store; excludes `*:Zone.Identifier` artifacts from rsync
  - **Example:** `python scripts/analysis/publish_results_from_drive_to_bucket.py --remaining-ok`
- `publish_results.sh`
  - **Purpose:** convenience wrapper for `publish_results_from_drive_to_bucket.py`
  - **Inputs:** same flags as the Python script (passthrough)
  - **Outputs:** same as publish pipeline
  - **Example:** `scripts/publish_results.sh --remaining-ok`
- `run_benchmark_v1.py`
  - **Purpose:** run the v1 benchmark bundle (math + ToM robustness)
  - **Inputs:** `--data-version`, `--model-id`, `--device`, `--max-items-*`
  - **Outputs:** `results/benchmark/v1/<timestamp>/...`
  - **Example:** `python scripts/run_benchmark_v1.py --device auto --max-items-math 2 --max-items-tom 2`
- `run_experiment.sh`
  - **Purpose:** eval-style wrapper for experiment YAML runs
  - **Inputs:** experiment YAML path + OmegaConf dotlist overrides
  - **Outputs:** task-dependent experiment artifacts under configured output dirs
  - **Example:** `bash run_experiment.sh configs/experiments/experiment.yaml tasks=[vocab] max_items_vocab=8`
- `submit_all_hosted_models_once_local.sh`
  - **Purpose:** run hosted models locally once each (deterministic option order) across all 6 tasks
  - **Inputs:** optional model list args; env overrides like `VERSION`, `DEVICE`, `BATCH_SIZE`
  - **Outputs:** `results/<model_name>/v1/<model_name>/...` with per-model summaries/caches
  - **Example:** `bash scripts/submit_all_hosted_models_once_local.sh gpt53 qwen3vl_30b_hf`
- `slurm/run_eval_multirun.sbatch`
  - **Purpose:** Slurm template for runner-based true-random multi-run evaluations
  - **Inputs:** sbatch exports (`MODEL`, `VERSION`, `NUM_RUNS`, `BATCH_SIZE`, optional `CONDA_ENV_NAME`/`CONDA_SH`, etc.)
  - **Outputs:** `results/<version>/<model>/<job-label>/<0001...>/...`
  - **Example:** `sbatch --export=ALL,MODEL=smolvlm2,VERSION=v1,NUM_RUNS=7 scripts/slurm/run_eval_multirun.sbatch`
- Gemma 3 smoke eval example: `python -m levante_bench.cli run-eval --task trog --model gemma3 --version v1 --device cuda`
- `run_smolvlmv2_vocab_eval.py`
  - **Purpose:** run vocab image-grid evaluation
  - **Inputs:** `--corpus-csv`, `--visual-dir`, `--model-id`
  - **Outputs:** predictions JSONL + summary JSON
  - **Example:** `python scripts/run_smolvlmv2_vocab_eval.py --help`

## Math pipeline

- `build_math_prompts.py`
  - **Purpose:** build EGMA math prompt JSONL for SmolVLM
  - **Inputs:** `--corpus-csv`, `--numberline-graphics-dir`, `--numberline-instruction-style`
  - **Outputs:** prompt JSONL
  - **Example:** `python scripts/build_math_prompts.py --help`
- `run_smolvlmv2_math_eval.py`
  - **Purpose:** run SmolVLM on math prompts (supports `image_paths`)
  - **Inputs:** `--input-jsonl`, `--model-id`, `--device`
  - **Outputs:** predictions JSONL + summary JSON
  - **Example:** `python scripts/run_smolvlmv2_math_eval.py --help`
- `analyze_math_type_accuracy.py`
  - **Purpose:** compute by-type accuracy/chance and generate chart
  - **Inputs:** prompts JSONL + predictions JSONL
  - **Outputs:** by-type CSV + PNG
  - **Example:** `python scripts/analyze_math_type_accuracy.py --help`

## ToM pipeline and utilities

- `run_smolvlmv2_tom_eval.py`
  - **Purpose:** stateful ToM evaluator (memory modes, prompt styles)
  - **Inputs:** corpus CSV + eval flags
  - **Outputs:** predictions JSONL + summary JSON
  - **Example:** `python scripts/run_smolvlmv2_tom_eval.py --help`
- `run_tom_robustness.py`
  - **Purpose:** orchestrate multi-seed ToM variant runs
  - **Inputs:** `--variants`, `--seeds`
  - **Outputs:** per-run and summary CSV/JSONL
  - **Example:** `python scripts/run_tom_robustness.py --help`
- `run_tom_symbolic_engine.py`
  - **Purpose:** symbolic ToM baseline
  - **Inputs:** corpus CSV
  - **Outputs:** predictions JSONL + summary JSON
  - **Example:** `python scripts/run_tom_symbolic_engine.py --help`
- `run_tom_modal_eval.py`
  - **Purpose:** evaluate ToM across visual input modes
  - **Inputs:** corpus + mode flags
  - **Outputs:** predictions and summary artifacts
  - **Example:** `python scripts/run_tom_modal_eval.py --help`
- `generate_tom_visual_descriptions.py`
  - **Purpose:** generate visual descriptions for ToM screenshots
  - **Inputs:** screenshot directory + model/flags
  - **Outputs:** description CSV/JSONL
  - **Example:** `python scripts/generate_tom_visual_descriptions.py --help`
- `postprocess_tom_visual_context.py`
  - **Purpose:** clean and normalize generated visual context
  - **Inputs:** generated description artifacts
  - **Outputs:** cleaned artifacts
  - **Example:** `python scripts/postprocess_tom_visual_context.py --help`
- `clean_tom_screenshot_csv.py`
  - **Purpose:** clean screenshot metadata CSVs
  - **Inputs:** screenshot CSV
  - **Outputs:** cleaned CSV
  - **Example:** `python scripts/clean_tom_screenshot_csv.py --help`
- `correlate_tom_screenshots.py`
  - **Purpose:** match screenshot files with ToM item prompts
  - **Inputs:** corpus + screenshot metadata
  - **Outputs:** correlation/report artifacts
  - **Example:** `python scripts/correlate_tom_screenshots.py --help`

## Vocab graphics utility

- `build_vocab_quadrant_graphics.py`
  - **Purpose:** build tracked 2x2 vocab graphics bundle
  - **Inputs:** vocab corpus + visual directory
  - **Outputs:** `data/assets/additional_images/vocab_graphics/images` + manifest + summary
  - **Example:** `python scripts/build_vocab_quadrant_graphics.py --help`

## Validation and reporting helpers

- `validate_all.sh`
  - **Purpose:** one-command validation for lint/tests/GPU/benchmarks
  - **Inputs:** optional flags `--full-benchmarks`, `--with-r-*`
  - **Outputs:** pass/fail plus benchmark artifacts
  - **Example:** `scripts/validate_all.sh --with-r-validation`
- `validate_r.sh`
  - **Purpose:** R/Redivis validation (package checks + optional comparison smoke)
  - **Inputs:** `--check-packages-only` or `--run-comparison-smoke`
  - **Outputs:** pass/fail + optional comparison CSV outputs
  - **Example:** `scripts/validate_r.sh --run-comparison-smoke --version 2026-03-24`
- `list_benchmark_results.py`
  - **Purpose:** show benchmark/prompt experiment history with deltas
  - **Inputs:** `--results-root`, `--prompts-root`, `--limit`
  - **Outputs:** console summary tables
  - **Example:** `python scripts/list_benchmark_results.py --limit 20`
- `build_model_comparison_report.py`
  - **Purpose:** collect all `summary.csv` files and export detailed model comparison JSON
  - **Inputs:** `--results-root`, `--output-json`
  - **Outputs:** JSON with per-run metrics and per-model aggregated stats
  - **Example:** `python scripts/build_model_comparison_report.py --results-root results --output-json results/model-comparison-report.json`
- `plot_model_comparison_lines.py`
  - **Purpose:** plot line chart of task accuracies by model from the comparison JSON
  - **Inputs:** `--report-json`, `--output`, `--min-tasks`
  - **Outputs:** PNG line chart (tasks on x-axis, accuracy on y-axis)
  - **Example:** `python scripts/plot_model_comparison_lines.py --report-json results/model-comparison-report.json --output results/model-comparison-line-chart.png`
- `normalize_results_layout.py`
  - **Purpose:** migrate legacy `results/<model>/<version>/...` folders into canonical `results/<version>/<model-size[-lang]>/...`
  - **Inputs:** `--results-root`, optional `--apply` (default dry-run)
  - **Outputs:** moved/merged results folders; conflict skips are printed
  - **Example:** `python scripts/analysis/normalize_results_layout.py --results-root results --apply`
- `plot_aquila_stages.py`
  - **Purpose:** compare Aquila intermediate stages (`stage2a/b/c`, `stage3`) and final production performance by task
  - **Inputs:** `--results-root`, `--output`
  - **Outputs:** PNG with task-wise stage lines + mean-accuracy bars
  - **Example:** `python scripts/analysis/plot_aquila_stages.py --results-root scripts/results/aquila-checkpoints/2026-03-29`
- `check_parser_glitches.py`
  - **Purpose:** scan trial CSVs for parser anomalies (high unparseable/empty prediction rates), write a diagnostics report, and suggest parser/prompt fixes
  - **Inputs:** `--local` or `--bucket` (default bucket), `--results-root` (for local mode), `--bucket-results-url` and `--staging-dir` (for bucket mode), `--output-json`, `--output-markdown`, optional thresholds
  - **Outputs:** JSON + Markdown parser-glitch reports
  - **Example:** `python scripts/analysis/check_parser_glitches.py --bucket --bucket-results-url gs://levante-bench/results`
- `plot_human_accuracy_by_age_lines.py`
  - **Purpose:** aggregate human trial accuracy by age bin/language and plot task-wise line chart
  - **Inputs:** `--trials-csv`, `--min-age`, `--max-age`, `--bin-width`, `--min-samples`
  - **Outputs:** PNG line chart + CSV aggregate table with columns `age_bin,task_id,language,n,accuracy`
  - **Usage in dashboard:** powers `/api/human-age-accuracy` for model-vs-children comparison with shared task/language filters
  - **Example:** `python scripts/analysis/plot_human_accuracy_by_age_lines.py --trials-csv data/responses/v1/trials.csv`
- `estimate_model_irt_ability.py`
  - **Purpose:** score each model as a respondent on the children's IRT scale (one ability per task), test whether the children's item parameters fit the model's response pattern, and report an age equivalent only when they do
  - **Inputs:** `--version`, `--project-root`, `--min-items`, `--min-children`, `--n-sim`, `--seed`; needs `discrimination` and `guessing` columns in `data/responses/<version>/irt_models/*_item_params.csv` (re-run `scripts/data_prep/download_levante_data.R` if missing)
  - **Outputs:** `results/comparison/model_irt_ability.csv` (per task/model: `theta`, `theta_se`, `fit_z`, `fit_p`, `age_equivalent`, `age_status`) and `results/comparison/model_irt_item_dif.csv` (per item: model-vs-child differential item functioning)
  - **Example:** `python scripts/analysis/estimate_model_irt_ability.py --version v1`

## Notes

- Most scripts support `--help`; prefer checking each script's CLI for the latest flags.
- For end-to-end user workflows, start in the top-level `README.md` and `comparison/README.md`.

## Slurm Scripts

- `slurm/submit_historic_vlms_local.sh`
  - General local-model Slurm submitter.
  - Supports model overrides (including `model:size`), task overrides via `TASKS_CSV`, and env routing for CogVLM/SmolVLM.
- `slurm/submit_forced_binary_all_tasks.sh`
  - Canonical entry point for forced-binary scoring experiments.
  - Defaults to all tasks and the three primary models (`cogvlm`, `smolvlm2:256M`, `smolvlm2:500M`).
  - Writes to `results/forced_binary_all_tasks` by default.
- `slurm/run_historic_vlm_local.sbatch`
  - Job template used by `submit_historic_vlms_local.sh`.
  - Generates experiment YAML and runs `levante_bench.cli` in-cluster.
- `slurm/submit_lowres_image_sweep.sh` / `slurm/run_lowres_image_sweep.sbatch`
  - Utilities for image-resolution sweep experiments (`IMAGE_SIZE` variants).
- `slurm/run_eval_multirun.sbatch`
  - True-random multi-run template for repeated evaluations.
- `slurm/sync_historic_vlms_to_bucket.sh`
  - Sync utility for publishing selected result trees to bucket storage.

## Experimental Scripts

- `experimental/` mirrors scripts that are being iterated on before promotion to canonical locations.
- Current examples include:
  - `experimental/submit_lowres_image_sweep.sh`
  - `experimental/run_lowres_image_sweep.sbatch`
- Prefer `scripts/slurm/` versions for routine use unless a specific experimental variant is requested.
