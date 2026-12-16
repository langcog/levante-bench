"""Local WSL/Linux client. No network or transfer on preview."""

import argparse
import hashlib
import json
import os
import re
import shlex
import subprocess as sp
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HOST = "sherlock"
PROFILES = {
    "dev": ("dev", ""),
    "48gb": ("owners", "GPU_MEM:48GB|GPU_MEM:80GB|GPU_MEM:141GB"),
    "80gb": ("owners", "GPU_MEM:80GB|GPU_MEM:141GB"),
    "hopper": ("owners", "GPU_SKU:H100_SXM5|GPU_SKU:H200_SXM5"),
    "h200": ("owners", "GPU_SKU:H200_SXM5"),
    "public": ("gpu", "GPU_MEM:48GB|GPU_MEM:80GB"),
    "hns": ("hns", "GPU_MEM:48GB|GPU_MEM:80GB"),
}
LARGE_EXPERIMENTS = {
    "sherlock_qwen35_27b.yaml",
    "sherlock_qwen35_27b_de.yaml",
    "sherlock_qwen35_27b_es.yaml",
    "qwen3vl_30b_local_multirun.yaml",
}
VOCAB_27B = {
    "sherlock_qwen35_27b.yaml",
    "sherlock_qwen35_27b_de.yaml",
    "sherlock_qwen35_27b_es.yaml",
}
# One paper task per job so a short request can backfill and a bump loses one task.
_TASK_LIMITS = {
    "theory-of-mind": 60,
    "matrix-reasoning": 120,
    "mental-rotation": 120,
    "trog": 120,
    "egma-math": 240,
    "vocab": 240,
}
_MODEL_PREFIXES = (
    "sherlock_qwen35_27b",
    "sherlock_gemma4_31b",
    "sherlock_gemma4_26b",
    "sherlock_internvl35_38b",
)
TASK_MINUTES = {
    f"{prefix}_{lang}_{task}.yaml": minutes
    for prefix in _MODEL_PREFIXES
    for lang in ("de", "es")
    for task, minutes in _TASK_LIMITS.items()
}
LARGE_EXPERIMENTS.update(TASK_MINUTES)
LARGE_EXPERIMENTS.add("sherlock_gemma4_26b.yaml")


def run(*cmd, capture=False, **kwargs):
    return sp.run(
        cmd, check=True, text=True, stdout=sp.PIPE if capture else None, **kwargs
    ).stdout


def remote(script, *args, capture=False):
    return run(
        "ssh",
        "-o",
        "BatchMode=yes",
        HOST,
        shlex.join(["bash", "-l", "-s", "--", *args]),
        input='set -eo pipefail; umask 077; : "${SCRATCH:?}"\n' + script,
        capture=capture,
    )


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def inventory(folder, names):
    entries = {}
    for name in sorted(names):
        p = folder / name
        if (
            p.resolve() != p
            or not p.is_file()
            or any(s.startswith(".") for s in p.relative_to(folder).parts)
            or any(c in name for c in "\n\r\\")
        ):
            raise SystemExit(f"Unsafe or missing input: {name}")
        entries[name] = digest(p)
    return entries


def source_files():
    names = run(
        "git",
        "ls-files",
        "-z",
        "--",
        "src",
        "configs",
        "scripts/sherlock",
        "pyproject.toml",
        "uv.lock",
        capture=True,
    ).split("\0")
    return inventory(
        ROOT,
        [
            n
            for n in names
            if n
            and os.path.lexists(n)
            and (
                n.endswith((".py", ".yaml", ".csv", ".toml", ".lock", ".sbatch"))
                or n == "scripts/sherlock/requirements-py312.txt"
            )
        ],
    )


def assets(version):
    base = ROOT / "data/assets"
    folder = base / version / "visual"
    if folder.resolve() != folder or not folder.is_dir():
        raise SystemExit("Need a real data/assets/VERSION/visual directory")
    names = ["manifest.csv"]
    translations = base / version / "translations" / "item-bank-translations.csv"
    if translations.is_file() and not translations.is_symlink():
        names.append(str(translations.relative_to(base)))
    for p in folder.rglob("*"):
        if p.is_symlink():
            raise SystemExit(f"Symlink in assets: {p}")
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
            names.append(str(p.relative_to(base)))
    if len(names) == 1:
        raise SystemExit("No task images found")
    return base, inventory(base, names)


def upload(base, files, dest, previous=None):
    # Only the exact reviewed paths. Never mirror the checkout or delete remote files.
    reuse = ["--checksum", "--link-dest=" + previous] if previous else []
    run(
        "rsync",
        "-rt",
        *reuse,
        "--from0",
        "--files-from=-",
        "-e",
        "ssh -o BatchMode=yes",
        str(base) + "/",
        HOST + ":" + dest + "/",
        input="\0".join(files) + "\0",
    )


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=[
            "inspect",
            "probe",
            "setup",
            "smoke",
            "pilot",
            "eval",
            "status",
            "logs",
            "fetch",
        ],
    )
    parser.add_argument("job", nargs="?", type=int)
    parser.add_argument("--profile", choices=PROFILES, default="hopper")
    parser.add_argument("--pilot-size", choices=["27B", "0.8B"])
    parser.add_argument("--env", type=int, help="successful setup job ID")
    parser.add_argument("--version", help="reviewed asset version")
    parser.add_argument(
        "--experiment", help="tracked YAML basename under configs/experiments"
    )
    parser.add_argument(
        "--reuse", help="prior run.XXXXXXXXXX snapshot for unchanged assets"
    )
    parser.add_argument(
        "--submit", action="store_true", help="transfer and submit, not preview"
    )
    parser.add_argument(
        "--after", type=int, help="eval starts after this job exits 0"
    )
    a = parser.parse_args()
    if a.action == "inspect":
        return remote(
            'sh_part; echo "$HOME $SCRATCH"; module load python/3.12.1 uv gcc/12.4.0; python3 -V; uv --version; command -v rsync'
        )
    if a.action in ("status", "logs", "fetch"):
        if not a.job or a.job < 1:
            parser.error("positive job ID required")
        job = str(a.job)
        if a.action == "status":
            return remote(
                'squeue -u "$USER" -o "%.18i %.10P %.24j %.10T %.10M %R"; sacct -X -j "$1" -o JobID,State,ExitCode,Submit,Start,Elapsed,NodeList',
                job,
            )
        if a.action == "logs":
            return remote('tail -n 100 "$HOME/levante-logs/$1.log"', job)
        dest = Path.home() / "levante-sherlock-results" / job
        dest.mkdir(mode=0o700, parents=True, exist_ok=True)
        src = remote(
            'echo "$SCRATCH/levante-bench/results/$1"', job, capture=True
        ).strip()
        if not re.fullmatch(r"/[\w./-]+/levante-bench/results/" + job, src):
            parser.error("Unexpected results path")
        run(
            "rsync",
            "-rt",
            "--checksum",
            "-e",
            "ssh -o BatchMode=yes",
            HOST + ":" + src + "/",
            str(dest) + "/",
        )
        run(
            "rsync",
            "-t",
            "-e",
            "ssh -o BatchMode=yes",
            HOST + ":levante-logs/" + job + ".log",
            str(dest) + "/",
        )
        print(dest)
        return
    if a.job is not None:
        parser.error("unexpected job ID")
    if (a.action == "pilot") != bool(a.pilot_size):
        parser.error("pilot requires --pilot-size 27B or 0.8B; omit for other actions")
    large = a.pilot_size == "27B" or a.experiment in LARGE_EXPERIMENTS
    if large and a.profile not in ("80gb", "hopper", "h200"):
        parser.error("large BF16 runs require --profile 80gb, hopper or h200")
    if a.reuse and not re.fullmatch(r"run\.[a-zA-Z0-9]{10}", a.reuse):
        parser.error("invalid snapshot name")
    if a.action not in ("pilot", "eval") and (a.version or a.reuse):
        parser.error("asset options only apply to pilot/eval")
    if a.action != "eval" and a.experiment:
        parser.error("--experiment only applies to eval")
    if a.after is not None and (a.action != "eval" or a.after < 1):
        parser.error("--after applies to eval and requires a job ID")
    if a.action in ("smoke", "pilot", "eval") and (not a.env or a.env < 1):
        parser.error("--env SETUP_JOB_ID required")
    files = source_files()
    data = {}
    if a.action in ("pilot", "eval"):
        if not re.fullmatch(r"[A-Za-z0-9][\w.-]*", a.version or ""):
            parser.error("explicit --version required")
        base, data = assets(a.version)
        if a.action == "eval" and (
            not re.fullmatch(r"[\w-]+\.yaml", a.experiment or "")
            or "configs/experiments/" + a.experiment not in files
        ):
            parser.error("specify a tracked --experiment FILE.yaml")
    partition, constraint = PROFILES[a.profile]
    minutes = {"probe": 5, "setup": 60, "smoke": 10, "pilot": 30, "eval": 120}[a.action]
    if large and a.action == "pilot":
        minutes = 60
    if a.action == "eval" and a.experiment in VOCAB_27B:
        minutes = 240
    if a.action == "eval" and a.experiment in TASK_MINUTES:
        minutes = TASK_MINUTES[a.experiment]
    if a.action == "eval" and a.experiment == "sherlock_gemma4_26b.yaml":
        minutes = 360
    opts = ["sbatch", "--parsable", "--job-name=lb-" + a.action, f"--time={minutes}"]
    if a.after:
        opts.append(f"--dependency=afterok:{a.after}")
    if a.action == "setup":
        opts += ["-p", "normal", "-c", "4", "--mem=16G"]
    else:
        ram = 96 if large else (16 if partition == "dev" else 32)
        if (a.experiment or "").startswith("sherlock_internvl35_38b_"):
            ram = 160
        opts += [
            "-p",
            partition,
            "--gpus=1",
            "-c",
            "4",
            f"--mem={ram}G",
        ]
        if constraint:
            opts += ["--constraint=" + constraint]
    opts += [
        "scripts/sherlock/job.sbatch",
        a.action,
        str(a.env or 0),
        a.version or "-",
        a.experiment or a.pilot_size or "-",
    ]
    commit = run("git", "rev-parse", "HEAD", capture=True).strip()
    print(commit, len(files), "source files;", len(data), "asset files", flush=True)
    print(shlex.join(opts), flush=True)
    if not a.submit:
        print("Preview only. No network or writes.", *files, *data, sep="\n")
        return
    path = remote(
        'mkdir -p "$SCRATCH/levante-bench/runs" "$HOME/levante-logs"; mktemp -d "$SCRATCH/levante-bench/runs/run.XXXXXXXXXX"',
        capture=True,
    ).strip()
    if not re.fullmatch(r"/[\w./-]+/levante-bench/runs/run\.[A-Za-z0-9]+", path):
        parser.error("Unexpected snapshot path")
    print("Snapshot:", path, flush=True)
    upload(ROOT, files, path)
    if data:
        remote('mkdir -p "$1/data/assets"', path)
        previous = (
            path.rsplit("/", 1)[0] + "/" + a.reuse + "/data/assets" if a.reuse else None
        )
        upload(base, data, path + "/data/assets", previous)
    with tempfile.TemporaryDirectory() as d:
        folder = Path(d)
        (folder / "submission.json").write_text(
            json.dumps({"commit": commit, "command": opts}, indent=2)
        )
        files.update({"data/assets/" + k: v for k, v in data.items()})
        (folder / "inputs.sha256").write_text(
            "".join(f"{h}  {n}\n" for n, h in files.items())
        )
        upload(folder, ["submission.json", "inputs.sha256"], path)
    remote(
        'cd "$1"; shift; exec sbatch --output="$HOME/levante-logs/%j.log" --open-mode=append "$@"',
        path,
        *opts[1:],
    )


if __name__ == "__main__":
    main()
