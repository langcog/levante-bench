# Local Cursor to Stanford Sherlock

Keep the authoritative checkout on the workstation. Run these commands from the
repo root in Bash (WSL or Linux), not PowerShell or the OnDemand shell.
The client needs Python 3.10+, Git, OpenSSH and rsync, not a local GPU or Torch.
No GitHub checkout or Git credentials are needed on Sherlock.

## First connection

Use one WSL distro and Linux user for Cursor and the SSH master. Set up a
single alias in your **local** `~/.ssh/config` before catch-all defaults.
Merge with any existing entry. Replace the placeholder locally, never in Git.

    Host sherlock
        HostName login.sherlock.stanford.edu
        User YOUR_SUNET_ID
        ControlMaster auto
        ControlPath ~/.ssh/%C
        ControlPersist 8h

Sherlock does not accept SSH public keys. A normal password and Duo login
is sufficient. For optional Kerberos, follow [Stanford's GSSAPI instructions](https://www.sherlock.stanford.edu/docs/advanced-topics/connection/),
including both GSSAPI options in this host block. Do not overwrite an existing
system Kerberos config. Run `kinit YOUR_SUNET_ID@stanford.edu` locally if configured.
Keep ~/.ssh private. Verify the host key on first connection.

    ssh -O check sherlock
    ssh -MNf sherlock
    ssh -O check sherlock
    python3 scripts/sherlock/launch.py inspect

Only start the master if the first check fails. Authenticate interactively
yourself. The launcher uses BatchMode and will not prompt. OnDemand login
does not authenticate WSL. Close the master with `ssh -O exit sherlock` when done.
If using OnDemand for manual diagnosis paste **one physical line** per command.

## First run: stop and check each job

Each compute action without `--submit` prints the file list and Slurm command
without SSH, upload, or allocation. Review before submitting. Examples use
illustrative IDs: replace 101 with the probe ID, 102 with the successful setup
ID, and so on. Do not paste all steps together.

    python3 scripts/sherlock/launch.py probe
    python3 scripts/sherlock/launch.py probe --submit
    python3 scripts/sherlock/launch.py status 101
    python3 scripts/sherlock/launch.py logs 101
    python3 scripts/sherlock/launch.py fetch 101

The probe runs nvidia-smi without Python. Check the actual driver and device.
For a standalone OnDemand check without the client:

    sbatch --parsable -p owners --gpus=1 -C 'GPU_SKU:H100_SXM5|GPU_SKU:H200_SXM5' -c 4 --mem=32G -t 5 --wrap='hostname; nvidia-smi'

Read `slurm-JOBID.out` in that submission directory. **Do not use interactive
srun on owners**: Sherlock rejected it in the December 14, 2026 session.

    python3 scripts/sherlock/launch.py setup --submit
    python3 scripts/sherlock/launch.py status 102
    python3 scripts/sherlock/launch.py logs 102
    python3 scripts/sherlock/launch.py smoke --env 102 --submit

Setup is a CPU batch job, not a login-node install. It creates an isolated
environment by job ID, checks dependencies and records a freeze. Smoke imports
the benchmark and runs a CUDA matrix multiply. Confirm `COMPLETED`, `0:0` and
expected output for each job. A missing squeue row alone is not success.
Use `fetch` on the setup and smoke jobs too.

## Approved visual inputs and experiments

Replace VERSION with a real folder under data/assets. Preview first. Upload
only a reviewed item manifest and approved task images, **not** participant
records, responses, demographics, raw trials, secrets or external API keys.
Keep runs that fit 24 GB on the local RTX 3090 by default. Check active and
completed runs first; use a separate checkout if a local queue is in progress.
The recommended pilot uses five vocabulary items with Qwen3.5-27B, BF16 and
SDPA. Generation uses the paper baseline: 1024 new tokens and a 512-token
thinking budget. Weights alone need roughly 54 GB at two bytes per parameter. Use
80gb, hopper or h200. The 96G host RAM request is separate from GPU memory.
Use --pilot-size 0.8B only for a deliberate diagnostic, not a default sweep.
Model downloads may require network access; the adapter uses trust_remote_code.

    python3 scripts/sherlock/launch.py pilot --pilot-size 27B --env 102 --version VERSION --profile 80gb
    python3 scripts/sherlock/launch.py pilot --pilot-size 27B --env 102 --version VERSION --profile 80gb --submit
    python3 scripts/sherlock/launch.py fetch 104

German and Spanish vocabulary each use ten separate jobs, one true-random run
each. Prompt language `es` selects the es-CO item-bank column and template.
Each job uses the paper budget, 1024 new tokens and a 512-token thinking
budget, and asks for 4 hours. The asset upload includes
`translations/item-bank-translations.csv`. Chain the next job with `--after`,
and pass `--reuse` of the first snapshot.

    python3 scripts/sherlock/launch.py eval --env 102 --version VERSION --profile 80gb --experiment sherlock_qwen35_27b_de.yaml
    python3 scripts/sherlock/launch.py eval --env 102 --version VERSION --profile 80gb --experiment sherlock_qwen35_27b_es.yaml --reuse run.XXXXXXXXXX --after JOBID --submit

The other paper tasks are one task per job: ten German and ten Spanish runs
each of egma-math (4 hours), matrix-reasoning, mental-rotation, and trog
(2 hours), and theory-of-mind (1 hour). Vocabulary is not repeated. Each job
randomizes option order on its own seed.

    python3 scripts/sherlock/launch.py eval --env 102 --version VERSION --profile 80gb --experiment sherlock_qwen35_27b_de_egma-math.yaml --reuse run.XXXXXXXXXX

Gemma 4 31B uses the same one-task limits in German and Spanish. Attention is
SDPA because this environment has no FlashAttention wheel. Precision stays BF16.
Its weights declare Transformers 5.5, so use a setup built from the 5.5.4 pin.
Environment 55865258 stays on Transformers 5.3.0 for the Qwen runs.

    python3 scripts/sherlock/launch.py eval --env 102 --version VERSION --profile 80gb --experiment sherlock_gemma4_31b_de_egma-math.yaml --reuse run.XXXXXXXXXX

Gemma 4 26B-A4B uses the same German and Spanish one-task limits. The English
file is one six-task run, with a 6-hour limit, to complete the tenth English replicate.

    python3 scripts/sherlock/launch.py eval --env 102 --version VERSION --profile 80gb --experiment sherlock_gemma4_26b.yaml --reuse run.XXXXXXXXXX

InternVL 3.5 38B uses those same task limits. It asks for 160 GB of host
memory, matching the paper submission, and an 80 GB GPU.

    python3 scripts/sherlock/launch.py eval --env 102 --version VERSION --profile 80gb --experiment sherlock_internvl35_38b_de_theory-of-mind.yaml --reuse run.XXXXXXXXXX

The same large-memory checks cover qwen3vl_30b_local_multirun.yaml, a
separate six-task, ten-run workload, not a pilot. Review time limits before
requesting it. Custom YAML names do not infer resource requirements.

Append `--submit` only after reviewing scope. Add `--reuse run.XXXXXXXXXX`
with a prior printed snapshot basename to hard-link identical assets via
rsync checksums and transfer changes. Never edit remote snapshots in place.
The client sends tracked working-tree contents, including uncommitted edits
to tracked files, not untracked additions. Scope: src, configs, Sherlock
runtime files, pyproject and uv.lock; data only for pilot/eval:
`data/assets/manifest.csv` and PNG/JPEG/WebP under VERSION/visual. The filenames
are not a privacy review. Inspect the contents before authorizing transfer.
Same-different pair matching also uploads that task's item bank. An eval whose
experiment lists `theory-of-mind-images` also uploads
`VERSION/corpus/theory-of-mind/theory-of-mind-item-bank.csv`.
No remote delete, push, or pull. Remote writes stay inside
`$GROUP_HOME/levante-bench` and `$SCRATCH/levante-bench`.

The eval path calls `evaluation.runner.run_eval` directly to preserve model
size overrides, not the CLI's special vocab dispatch. Use runner YAML with
explicit local models and tasks, `task_overrides` for language, and a unique
model name per entry. Version, CUDA device, data and output roots are set by
the job. No hosted inference, response comparisons, audio or synthetic task
bundles are provisioned. Multiple deterministic runs collapse to one in the
runner. Verify counts and labels in addition to summary files.

## Scheduling and recovery

The December 14, 2026 inventory was a node count, not a queue estimate.
Refresh with `sh_part` and `sinfo -N -h -p owners,gpu,hns -o "%P %N %G %T %f"`.
The lab's dedicated partition was CPU-only. Do not carry over Marlowe's
preempt partition, project/account, stockcuda or Conda paths.

| Profile | Partition | Constraint at inventory time |
|---|---|---|
| hopper (default) | owners | H100 or H200, 51 nodes |
| h200 | owners | H200 141 GB, 20 nodes |
| 80gb | owners | 80 or 141 GB, 74 nodes |
| 48gb | owners | 48, 80 or 141 GB, 122 nodes |
| public | gpu | 48 or 80 GB |
| hns | hns | 48 or 80 GB if authorized |
| dev | dev | MIG, for diagnostics only |

These are explicit OR lists, not numerical comparisons. Host RAM is separate
from VRAM. Owners jobs can be preempted, and Slurm then restarts them under the
same job ID. Same-different pair matching (`sds_pairs: true`) picks up after its
last finished board. Other evaluations start over: fetch partial results,
inspect the state and plan a fresh submission.
If a connection drops during submission check `ssh sherlock 'squeue -u "$USER"'`
and accounting before retrying. For a pending job check Reason, not idle totals.

Durable files are kept on `$GROUP_HOME/levante-bench`
(`/home/groups/mcfrank/levante-bench`): `runs/` snapshots, `envs/`
virtualenvs, `logs/JOBID.log`, and `results/JOBID/` copied when a job
exits. The job writes that results directory on scratch first. Scratch
also holds short-term data that can be rebuilt or purged:
`$SCRATCH/levante-bench/{results,huggingface,uv-cache,tmp}`. Model
weights stay on scratch so GPU jobs do not read them from the group
share. A setup ID already on scratch is still used when the share has
no matching environment. Scratch files that are not modified for 90
days are purged. Fetch to `~/levante-sherlock-results/JOBID/` promptly,
from the share and then from scratch results or `$HOME/levante-logs`.
Preserve the exact checkout separately: inputs.sha256 identifies
content but cannot restore uncommitted edits. Fetch includes log,
submission, checksums and available outputs, not model weights. Record
model revision separately for publication.

## Dependencies and validation

Use [Sherlock Python modules](https://www.sherlock.stanford.edu/docs/software/using/python/)
python/3.12.1, uv and gcc/12.4.0. Do not mix the system PyTorch module into
this venv. The repository lock at 612e6d3 omits direct dependencies including
pyarrow and json-repair. The separate Linux pins use pyproject's vlm extra
with the three core versions from uv.lock, not the older requirements.txt.
Regenerate only on a reviewed dependency change, then create a new setup ID:

    uv pip compile --python-version 3.12 --python-platform x86_64-manylinux_2_17 --extra vlm pyproject.toml --index https://download.pytorch.org/whl/cu124 --index-strategy unsafe-best-match --only-binary :all: --overrides <(printf '%s\n' 'torch==2.6.0+cu124' 'torchvision==0.21.0+cu124' 'transformers==5.5.4' 'pyarrow==18.1.0') --no-header --no-annotate --emit-index-url --emit-build-options -o scripts/sherlock/requirements-py312.txt

Sherlock nodes are CentOS 7 (glibc 2.17). Torch 2.11 wheels are
manylinux_2_28 and the PyPI build is CUDA 13, which driver 550 cannot load.
These pins use torch 2.6.0+cu124, whose CUDA libraries need glibc 2.16 and
match the probed CUDA 12.4 driver. Torchvision stays on the 0.21 release
that belongs to that torch. PyArrow 23+ has no CentOS 7 wheel, so the pin
is 18.1.0. Resolution allows wheels only. The model, BF16, and SDPA are
unchanged.
The setup install uses `--index-strategy unsafe-best-match` so exact pins
can come from PyPI when the CUDA index also publishes that package name.
If the driver or compute-node network is incompatible, stop and diagnose;
do not blindly load a CUDA toolkit, change the global lock, or downgrade
the experiment. Check the setup log for module,
wheel or network issues. Environment readiness hashes must match the snapshot.

    bash -n scripts/sherlock/job.sbatch
    python3 scripts/sherlock/test_launch.py

Tests use Python 3.11+, local rsync and simulated SSH/Slurm. They do not prove
GPU availability, driver compatibility or successful inference.
See [job scheduling](https://www.sherlock.stanford.edu/docs/user-guide/running-jobs/),
[GPU features](https://www.sherlock.stanford.edu/docs/user-guide/gpu/) and
[Slurm constraints](https://slurm.schedmd.com/sbatch.html).
