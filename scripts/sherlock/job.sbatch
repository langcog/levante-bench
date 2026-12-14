#!/bin/bash -l
# Resource requests are supplied by launch.py, not by the Marlowe wrappers.
set -eo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?}"
root="${SCRATCH:?}/levante-bench"
out="$root/results/${SLURM_JOB_ID:?}"
mkdir -p "$out"
cp submission.json inputs.sha256 "$out/"
echo "job=$SLURM_JOB_ID host=$(hostname) snapshot=$PWD start=$(date -u +%FT%TZ)"
sha256sum --quiet -c inputs.sha256
if [[ $1 != setup ]]; then
    nvidia-smi | tee "$out/nvidia-smi.txt"
    nvidia-smi -L
    if [[ $1 == probe ]]; then exit 0; fi
fi
module load python/3.12.1 uv gcc/12.4.0
export UV_PYTHON="$(command -v python3)"
export UV_CACHE_DIR="$root/uv-cache" HF_HOME="$root/huggingface"
export TMPDIR="$out/tmp" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
mkdir -p "$UV_CACHE_DIR" "$HF_HOME" "$TMPDIR"
pins=scripts/sherlock/requirements-py312.txt
if [[ $1 == setup ]]; then
    envdir="$root/envs/$SLURM_JOB_ID"
    mkdir -p "$root/envs"
    mkdir "$envdir"
    uv venv --python "$UV_PYTHON" "$envdir/venv"
    py="$envdir/venv/bin/python"
    uv pip install --python "$py" --index-strategy unsafe-best-match -r "$pins"
    uv pip check --python "$py"
    uv pip freeze --python "$py" > "$out/freeze.txt"
    "$py" -c 'import torch, torchvision, transformers, omegaconf; print(torch.__version__, torch.version.cuda)'
    sha256sum "$pins" pyproject.toml > "$envdir/ready.sha256"
    exit 0
fi
sha256sum -c "$root/envs/$2/ready.sha256"
export PYTHONPATH="$PWD/src"
py="$root/envs/$2/venv/bin/python"
"$py" scripts/sherlock/compute.py "$1" "$out" "$3" "$4"
