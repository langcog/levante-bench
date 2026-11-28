# Environment Split: Benchmark vs Aquila

Use separate virtual environments to avoid dependency conflicts between:

- **Core benchmark models** (`smolvlm2`, `qwen35`, `internvl35`, `tinyllava`)
- **Aquila intermediate checkpoints** (`aquila_vl` via LLaVA-NeXT)

## 1) Core benchmark environment

- Path: `.venv`
- Key stack: `transformers>=4.57`, `tokenizers 0.22+`

Activate:

```bash
source .venv/bin/activate
```

Sanity check:

```bash
python - <<'PY'
import transformers
from transformers import AutoModelForImageTextToText
print(transformers.__version__)
print("AutoModelForImageTextToText OK")
PY
```

## 2) Aquila / LLaVA environment

- Path: `.venv-aquila`
- Key stack: `llava`, `transformers==4.40.0.dev0` (LLaVA-compatible), `tokenizers~=0.15`

Activate:

```bash
source .venv-aquila/bin/activate
```

Run Aquila experiment:

```bash
PYTHONPATH=src python -m levante_bench.cli experiment=configs/experiments/aquila_vl.yaml device=cuda
```

### BabyLLaVA-V2 (`babyllava_v2`, `babyllava_v2_native`)

BabyLLaVA-V2 ships as its own `llava` fork, which shares a package name with
LLaVA-NeXT and pins versions that do not install on Python 3.12. It runs in
`.venv-aquila` with a clone of the fork placed first on `PYTHONPATH`:

```bash
git clone https://github.com/ShawnKing98/BabyLLaVA-V2 .tmp/BabyLLaVA-V2   # tested at 986c55a
pip install ipdb json-repair   # imported by the fork / by levante_bench

PYTHONPATH=src:.tmp/BabyLLaVA-V2 python -m levante_bench.cli run-eval \
  --model babyllava_v2 \
  --task vocab --task trog --version v1 --device cuda \
  --true-random-option-order --num-runs 10
```

`babyllava_v2_native` is the same checkpoint prompted in the model's own
Picture Vocabulary format. Run it as a separate command on a small GPU: the
runner keeps the previous model loaded, and two copies do not fit in 4 GB.

Only the inference files (2.6 GB) are downloaded from
`wsashawn/babyllava_v2_instruction_ft`; the model needs about 2.7 GB of GPU memory.
`aquila_vl` does not work while the fork is on `PYTHONPATH`.

Validation status (Nov 2026): the loaded weights match the published checkpoint
and prompting follows the authors' DevCV Toolbox evaluation code. On samples of
the public Ego4D DevCV tasks this setup scores 24% on Picture Vocabulary (paper:
23.4%) and 32% on counting (paper: 42.1%, chance 8.3%), but 36% on Left/Right
(paper: 82.2%). The Left/Right gap is unexplained, so treat results from this
adapter as provisional until it is checked against the authors' own environment.

## Notes

- Do **not** run standard benchmark models inside `.venv-aquila`.
- Do **not** run `aquila_vl` inside `.venv`.
- If you reinstall dependencies in one env, re-check with `python -m levante_bench.cli list-models` and a one-trial smoke test.
