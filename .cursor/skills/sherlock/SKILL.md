---
name: sherlock
description: Run levante-bench on Stanford Sherlock from local Cursor/WSL. Use for Sherlock access checks, snapshots, GPU setup, Slurm submission, queue diagnosis, pilot validation and retrieval. Not for Marlowe.
---

# Sherlock operator

Read [the runbook](../../../scripts/sherlock/README.md). Execute locally from
the checkout in the same WSL distro and user as the authenticated SSH connection.
Do not move the editor, credentials or the entire repository onto the cluster.
Keep durable Sherlock files on `$GROUP_HOME/levante-bench`. Leave
short-term job files, caches and model weights on `$SCRATCH/levante-bench`.
Jobs copy results to the share when they exit.

Default split: the local RTX 3090 handles Qwen workloads fitting 24 GB;
Sherlock is primarily for larger models without reducing precision. Check local
processes, pending scripts and completed outputs against model, size, task,
version, language, precision and run seed. If the workstation is unavailable,
report its status as unknown. Never stop or duplicate an existing run, or
switch branches in an active run's working tree. Use a separate worktree.
Prefer a five-item Qwen3.5-27B BF16 pilot on 80gb or hopper, not a small-model
sweep. Only use 0.8B for explicitly requested diagnostics or parity checks.

1. Establish scope: diagnostic, environment, pilot, or named evaluation. Inspect
   `git status --short`, the model YAML, task assets and the requested run count.
   Do not change branches, stage unrelated work, or push data. New files must
   be explicitly tracked to enter a snapshot. Warn about missing/untracked inputs.
2. Check `ssh -O check sherlock`. If absent ask the human to open the master
   from the WSL terminal; never request or store passwords, tickets or Duo codes.
   Run `python3 scripts/sherlock/launch.py inspect` and note the actual partitions.
3. Use `probe` first, then `setup`, then `smoke --env SETUP_ID`. Preview before
   appending `--submit`. Only submit within authorized scope; a setup can download
   many GB. Wait for COMPLETED and exit 0 at each gate. Reuse a validated setup ID
   for unchanged dependencies. Do not assume the driver supports CUDA 13.
4. For an approved visual asset set, review the preview list and manifest.
   Run `pilot` before scaling. Verify five parseable predictions, correct image
   paths, model and version. Accuracy is not the smoke criterion. Check any
   trusted remote model code and licensing before downloading.
5. For `eval`, use a reviewed local-model runner YAML. Do not silently change
   precision, model size, language, item selection or randomization to fit.
   A full evaluation is not authorization for hosted APIs or a model sweep.
6. Record job ID and snapshot path immediately. Use status, logs and fetch.
   Inspect summary rows, counts, missing/invalid outputs, hardware and timing.
   Report local result location, exact command, environment ID, source revision,
   assets, Slurm state and remaining limitations. No automatic repeat after a
   disconnect, timeout, preemption or partial output. Check existing jobs first.

To change this integration, run `python3 scripts/sherlock/test_launch.py`
and `bash -n scripts/sherlock/job.sbatch`. Keep the Marlowe path independent.
