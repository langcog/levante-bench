# Architecture

A short orientation, not an audit. Checked against the `sds` branch at
`bf4f4f7` on 2026-12-30 unless a line says otherwise.

## Components

| Component | Where | Role |
|---|---|---|
| CLI | `src/levante_bench/cli.py` | `levante-bench` command, plus `experiment=FILE.yaml` mode |
| Runner | `src/levante_bench/evaluation/runner.py` | `run_eval(cfg)`: every model on every task, with caching and output files |
| Tasks | `src/levante_bench/tasks/`, `configs/tasks/` | One dataset class per task; turns manifest rows into trials |
| Prompts | `configs/prompts/*.yaml`, `src/levante_bench/prompts/rendering.py` | Prompt text by task and language |
| Models | `src/levante_bench/models/`, `configs/models/` | One adapter per model family. `base.py` adds the answer-format text and parses answers |
| Runtime API | `src/levante_bench/runtime/` | `load_model`, `run_trials` for other repos ([doc](../runtime_exports.md)) |
| Data preparation | `scripts/data_prep/` | Downloads assets (Python) and children's data (R) |
| Comparison | `comparison/compare_levante.R` | Item accuracy and KL divergence by ability bin ([doc](../../comparison/README.md)) |
| Analysis | `scripts/analysis/`, `analyses.qmd` | Plots, reports and one-off checks. Quarto pages include `_disclaimer.qmd` (AI-generated and preliminary-analysis banners) |
| Clusters | `scripts/sherlock/`, `scripts/slurm/` | Sherlock and Marlowe. Kept separate on purpose |
| Dashboard | `api/`, `public/`, `vercel.json` | Vercel functions and a static page |
| Child persona | `shared/persona/` | Age profiles and persona text ([doc](../../shared/persona/README.md)) |

## Data flow

1. Assets go to `data/assets/<version>/`, with `data/assets/manifest.csv` listing
   the items. Children's data goes to `data/responses/<version>/`.
2. A task dataset reads the manifest, orders the options and renders the prompt.
3. The model adapter adds the answer format, runs the model and parses the answer.
4. The runner writes a CSV and `.npy` per task, `summary.csv`, `metadata.json` and
   `cache/responses.json` under `results/<version>/<model>-<size>[-<lang>]/`. Runs
   with random option order get numbered subfolders (`0001`, `0002`, ...).
5. R compares those outputs with the children's data.

`data/` and `results/` hold local data, and `results/` is git-ignored.
`results/v1-1/` is a local curated copy of checked runs; see the
[handoff](handoffs/v1-1-known-good.md).

Two things that are easy to miss:

- The same-different task only loads the "which card" items
  (`src/levante_bench/tasks/same_different_selection.py`). The pair-matching game
  runs through `scripts/analysis/sds_pairs.py`, or on Sherlock with
  `sds_pairs: true` in the experiment file (`scripts/sherlock/compute.py`).
- Prompt templates lose their line breaks when loaded (`_clean_template` in
  `rendering.py`).
- Paper Stories (`theory-of-mind`) sends the answer pictures and the story as
  text. Children also see a scene picture on each story beat. The separate
  task `theory-of-mind-images` (`src/levante_bench/tasks/theory_of_mind_images.py`)
  sends those scene pictures as well. Checked 2026-12-31.

## Commands

Run from the repo root. "Ran" means it was run on 2026-12-30 on the WSL workstation.

| Command | Status |
|---|---|
| `PYTHONPATH=src .venv/bin/python -m pytest -q tests` | Ran: 150 passed, 3 failed, 13 skipped. See [known failures](troubleshooting.md#three-tests-fail) |
| `.venv/bin/python -m ruff check src tests` | Ran: 5 existing errors |
| `python3 scripts/sherlock/test_launch.py` | Ran: 7 passed. Offline |
| `PYTHONPATH=src .venv/bin/python -m levante_bench.cli list-tasks` (and `list-models`) | Ran |
| `python3 scripts/sherlock/launch.py eval ...` | Ran, both preview and submit. Options are in the [runbook](../../scripts/sherlock/README.md) |
| `./run_experiment.sh configs/experiments/FILE.yaml` | Documented; not run in this pass |
| `LEVANTE_RUN_INTEGRATION=1 python -m pytest` | Documented; not run |
| `levante-bench run-comparison --task T --model M` | Documented; not run |

Install steps are in the [README](../../README.md#install-pinned). Aquila and
BabyLLaVA need a second environment ([environment-split.md](../environment-split.md)).
No CI configuration was found in the tracked files, and there is no build step
beyond the Python package (`pyproject.toml`) and Vercel.

## External services

| Service | Used for | Evidence |
|---|---|---|
| Google Cloud Storage, `levante-bench` bucket | Assets and published results, including `results/v1_math_fix/` for the 2026-12-31 math-prompt reruns that match the paper generation settings, and `results/v1-1/` for the curated checked copy uploaded the same day | `src/levante_bench/config/defaults.py`, `api/` |
| Redivis | Children's trials and IRT models | `scripts/data_prep/download_levante_data.R` |
| Hugging Face | Model weights and hosted models | `configs/models/`, `src/levante_bench/models/hf_hosted.py` |
| OpenAI and Gemini APIs | Hosted models | `src/levante_bench/models/gpt.py`, `gemini.py` |
| Vercel | Dashboard | `vercel.json`. Current deployment **not verified** |
| Stanford Sherlock | GPU jobs | [Runbook](../../scripts/sherlock/README.md). Job completed 2026-12-30 |
| Marlowe | GPU jobs | [Slurm launchers](../../scripts/slurm/README.md). Access **not verified** |

## Related repositories

- **levante-qa** keeps a copy of `shared/persona/` (reported in
  [its README](../../shared/persona/README.md); **not verified** on that side).
- **core-tasks** holds the task code children use. A checkout at `6e5c13dc` was
  read on 2026-12-30. Its instruction text matches
  `data/assets/v1/translations/item-bank-translations.csv` through shared item ids.
- **ShapeBias** is the example user of the runtime API in
  [runtime_exports.md](../runtime_exports.md); **not verified**.

## Not covered

The analysis scripts one by one, the dashboard's behaviour, the Croissant
publishing steps, and how other branches differ (for example `v2`).
