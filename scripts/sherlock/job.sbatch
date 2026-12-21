#!/bin/bash -l
# Resource requests are supplied by launch.py, not by the Marlowe wrappers.
set -eo pipefail
umask 027
cd "${SLURM_SUBMIT_DIR:?}"
# Share keeps snapshots, environments, logs and a copy of results.
# The job writes results on scratch, then copies them on the way out.
keep="${GROUP_HOME:?}/levante-bench"
scratch="${SCRATCH:?}/levante-bench"
work="$scratch/results/${SLURM_JOB_ID:?}"
kept="$keep/results/${SLURM_JOB_ID:?}"
out="$work"
mkdir -p "$out"

copy_kept() {
    local status=$?
    if [[ -d $work ]]; then
        # Scratch ACLs cannot be preserved on group home. Inherit its permissions.
        if ! mkdir -p "$kept" || ! cp -R "$work"/. "$kept"/; then
            echo "failed to copy results to $kept" >&2
            if [[ $status -eq 0 ]]; then
                status=1
            fi
        fi
    fi
    exit "$status"
}
trap copy_kept EXIT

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
export UV_CACHE_DIR="$scratch/uv-cache" HF_HOME="$scratch/huggingface"
export XDG_CACHE_HOME="$scratch/xdg-cache" PIP_CACHE_DIR="$scratch/pip-cache"
if [[ -n ${L_SCRATCH_JOB:-} ]]; then
    export TMPDIR="$L_SCRATCH_JOB/tmp"
else
    export TMPDIR="$scratch/tmp/${SLURM_JOB_ID:?}"
fi
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
if [[ -f "${HOME}/.config/levante-bench.env" ]]; then
    set -a
    # shellcheck disable=SC1091
    source "${HOME}/.config/levante-bench.env"
    set +a
fi
mkdir -p "$UV_CACHE_DIR" "$HF_HOME" "$TMPDIR"
pins=scripts/sherlock/requirements-py312.txt
if [[ $1 == setup ]]; then
    requirements=("$pins")
    if [[ $4 == ministral ]]; then
        requirements+=(requirements-ministral.txt)
    fi
    if [[ $2 == 0 ]]; then
        envdir="$keep/envs/$SLURM_JOB_ID"
        mkdir -p "$keep/envs"
        mkdir "$envdir"
        uv venv --python "$UV_PYTHON" "$envdir/venv"
        uv pip install --python "$envdir/venv/bin/python" --index-strategy unsafe-best-match "${requirements[@]/#/-r}"
    else
        envdir="$keep/envs/$2"
        sha256sum -c "$envdir/ready.sha256"
        echo "Validating existing setup $2 without installing"
    fi
    py="$envdir/venv/bin/python"
    uv pip check --python "$py"
    uv pip freeze --python "$py" > "$out/freeze.txt"
    "$py" -c 'import torch, torchvision, transformers, omegaconf; print(torch.__version__, torch.version.cuda)'
    if [[ $4 == ministral ]]; then
        "$py" -c 'import cv2, accelerate, transformers; assert hasattr(transformers, "Mistral" "CommonBackend"); assert hasattr(transformers, "Mistral3For" "ConditionalGeneration")'
    fi
    if [[ $2 == 0 ]]; then
        sha256sum "${requirements[@]}" pyproject.toml > "$envdir/ready.sha256"
    fi
    exit 0
fi
if [[ -d "$keep/envs/$2" ]]; then
    envdir="$keep/envs/$2"
elif [[ -d "$scratch/envs/$2" ]]; then
    envdir="$scratch/envs/$2"
else
    echo "missing environment $2" >&2
    exit 1
fi
sha256sum -c "$envdir/ready.sha256"
export PYTHONPATH="$PWD/src"
py="$envdir/venv/bin/python"
"$py" scripts/sherlock/compute.py "$1" "$out" "$3" "$4"
