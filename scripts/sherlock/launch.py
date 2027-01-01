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
# `$GROUP_HOME/levante-bench`. Scratch holds job I/O, caches and temp files.
KEEP = "/home/groups/mcfrank/levante-bench"
PROFILES = {
    "dev": ("dev", ""),
    "16gb": (
        "owners",
        "(GPU_MEM:16GB|GPU_MEM:24GB|GPU_MEM:32GB|GPU_MEM:40GB)&(GPU_CC:7.0|GPU_CC:8.0|GPU_CC:8.6)",
    ),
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
    "sherlock_qwen_fix_27b_en.yaml",
    "sherlock_qwen_fix_27b_de.yaml",
    "sherlock_qwen_fix_27b_es.yaml",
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
SDS_PAIR_EXPERIMENTS = {
    "sherlock_sds_qwen35_27b.yaml",
    "sherlock_sds_gemma4_31b.yaml",
    "sherlock_sds_gemma4_31b_notidentical.yaml",
    "sherlock_sds_qwen35_27b_think2048.yaml",
    "sherlock_sds_gemma4_26b.yaml",
    "sherlock_sds_gemma4_26b_chat_norestate.yaml",
    "sherlock_sds_gemma4_26b_game_chat_norestate.yaml",
    "sherlock_sds_gemma4_e2b_game_chat_norestate.yaml",
    "sherlock_sds_gemma4_e4b_game_chat_norestate.yaml",
    "sherlock_sds_tinyllava_3p1b_game_chat_norestate.yaml",
    "sherlock_sds_gemma4_31b_chat_norestate.yaml",
    "sherlock_sds_gemma4_31b_game_chat_norestate.yaml",
    "sherlock_sds_gemma4_31b_chat_norestate_someway.yaml",
    "sherlock_sds_qwen35_27b_chat_norestate.yaml",
    "sherlock_sds_qwen35_27b_game_chat_norestate.yaml",
    "sherlock_sds_internvl35_8b.yaml",
    "sherlock_sds_internvl35_14b.yaml",
    "sherlock_sds_internvl35_38b.yaml",
    "sherlock_sds_internvl35_8b_chat_norestate.yaml",
    "sherlock_sds_internvl35_14b_chat_norestate.yaml",
    "sherlock_sds_internvl35_14b_game_chat_norestate.yaml",
    "sherlock_sds_internvl35_38b_chat_norestate.yaml",
    "sherlock_sds_internvl35_38b_game_chat_norestate.yaml",
    "sherlock_sds_ministral_14b.yaml",
    "sherlock_sds_ministral_14b_chat_norestate.yaml",
    "sherlock_sds_ministral_14b_game_chat_norestate.yaml",
    "sherlock_sds_molmo2_7b.yaml",
    "sherlock_sds_gemma4_26b_orders10.yaml",
    "sherlock_sds_internvl35_8b_orders10.yaml",
    "sherlock_sds_internvl35_14b_orders10.yaml",
    "sherlock_sds_internvl35_38b_orders10.yaml",
    "sherlock_sds_ministral_14b_orders10.yaml",
    "sherlock_sds_qwen35_4b_orders10.yaml",
    "sherlock_sds_qwen35_9b_orders10.yaml",
    "sherlock_sds_qwen35_27b_orders10.yaml",
    "sherlock_sds_molmo2_7b_orders10.yaml",
    "sherlock_sds_smolvlm2_256m_orders10.yaml",
    "sherlock_sds_smolvlm2_500m_orders10.yaml",
    "sherlock_sds_smolvlm2_2b_orders10.yaml",
}
LARGE_EXPERIMENTS.update(SDS_PAIR_EXPERIMENTS)
SDS_PAIR_INPUTS = (
    "scripts/analysis/sds_pairs.py",
    "scripts/analysis/sds_children.py",
)
# 9B fits an A40, so these limits stay out of LARGE_EXPERIMENTS.
QWEN9B_MINUTES = {
    f"sherlock_qwen35_9b_{lang}_{task}.yaml": minutes
    for lang in ("de", "es")
    for task, minutes in _TASK_LIMITS.items()
}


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
        input=(
            'set -eo pipefail; umask 027; : "${SCRATCH:?}"; : "${GROUP_HOME:?}"; '
            'keep="$GROUP_HOME/levante-bench"\n'
            + script
        ),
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
        "scripts/analysis/sds_pairs.py",
        "scripts/analysis/sds_children.py",
        "requirements-ministral.txt",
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
                or n in {"scripts/sherlock/requirements-py312.txt", "requirements-ministral.txt"}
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
        "--chmod=Dg+rx,Fg+r",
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
    ministral_pilots = ("ministral-3B", "ministral-8B", "ministral-14B")
    parser.add_argument("--pilot-size", choices=["27B", "0.8B", *ministral_pilots])
    parser.add_argument("--ministral", action="store_true", help="setup with Ministral dependencies")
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
    parser.add_argument(
        "--split-runs", action="store_true",
        help="schedule the ten Ministral replicates as separate one-hour array jobs",
    )
    a = parser.parse_args()
    ministral_eval = a.experiment == "ministral.yaml" or bool(
        re.fullmatch(
            r"ministral_(3b|8b|14b)(_(de|es))?(_(baseline|forced))?\.yaml",
            a.experiment or "",
        )
    )
    if a.split_runs and (a.action != "eval" or not ministral_eval):
        parser.error("--split-runs requires a Ministral evaluation")
    is_8b = a.pilot_size == "ministral-8B" or (a.experiment or "").startswith("ministral_8b")
    is_14b = a.pilot_size == "ministral-14B" or (a.experiment or "").startswith("ministral_14b")
    if is_8b and a.profile != "16gb":
        parser.error("Ministral 8B BF16 uses a 40GB GPU")
    if is_14b and a.profile not in {"48gb", "80gb", "hopper", "h200"}:
        parser.error("Ministral 14B BF16 requires a 48GB or larger GPU")
    if a.action == "inspect":
        return remote(
            'sh_part; echo "$HOME $SCRATCH $keep"; module load python/3.12.1 uv gcc/12.4.0; python3 -V; uv --version; command -v rsync'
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
            return remote(
                'if [[ -f $keep/logs/$1.log ]]; then tail -n 100 "$keep/logs/$1.log"; '
                'elif [[ -f $HOME/levante-logs/$1.log ]]; then tail -n 100 "$HOME/levante-logs/$1.log"; '
                'else echo "no log for $1" >&2; exit 1; fi',
                job,
            )
        dest = Path.home() / "levante-sherlock-results" / job
        dest.mkdir(mode=0o700, parents=True, exist_ok=True)
        src = remote(
            'if [[ -d $keep/results/$1 ]]; then echo "$keep/results/$1"; '
            'elif [[ -d $SCRATCH/levante-bench/results/$1 ]]; then echo "$SCRATCH/levante-bench/results/$1"; '
            'else echo "no results for $1" >&2; exit 1; fi',
            job,
            capture=True,
        ).strip()
        if not re.fullmatch(
            rf"(?:{re.escape(KEEP)}|/[\w./-]+/levante-bench)/results/{job}",
            src,
        ):
            parser.error("Unexpected results path")
        log = remote(
            'if [[ -f $keep/logs/$1.log ]]; then echo "$keep/logs/$1.log"; '
            'elif [[ -f $HOME/levante-logs/$1.log ]]; then echo "$HOME/levante-logs/$1.log"; '
            'else echo "no log for $1" >&2; exit 1; fi',
            job,
            capture=True,
        ).strip()
        if not re.fullmatch(
            rf"(?:{re.escape(KEEP)}/logs|/[\w./-]+/levante-logs)/{job}\.log",
            log,
        ):
            parser.error("Unexpected log path")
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
            HOST + ":" + log,
            str(dest) + "/",
        )
        print(dest)
        return
    if a.job is not None:
        parser.error("unexpected job ID")
    if (a.action == "pilot") != bool(a.pilot_size):
        parser.error("pilot requires --pilot-size; omit for other actions")
    if a.ministral and a.action != "setup":
        parser.error("--ministral only applies to setup")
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
    ministral = a.pilot_size in ministral_pilots or ministral_eval
    if a.ministral or ministral:
        for required in ("requirements-ministral.txt", "src/levante_bench/models/ministral.py",
                         "configs/models/ministral.yaml"):
            if required not in files:
                parser.error(f"Missing tracked input: {required}")
    sds_pairs = a.action == "eval" and a.experiment in SDS_PAIR_EXPERIMENTS
    if sds_pairs:
        for required in SDS_PAIR_INPUTS:
            if required not in files:
                parser.error(f"Missing tracked input: {required}")
    data = {}
    if a.action in ("pilot", "eval"):
        if not re.fullmatch(r"[A-Za-z0-9][\w.-]*", a.version or ""):
            parser.error("explicit --version required")
        base, data = assets(a.version)
        if ministral_eval:
            data = {
                name: digest for name, digest in data.items()
                if name in {"manifest.csv", f"{a.version}/translations/item-bank-translations.csv"} or (
                    name.startswith(f"{a.version}/visual/")
                    and "/same-different-selection/" not in name
                )
            }
        if sds_pairs:
            corpus = (
                f"{a.version}/corpus/same-different-selection/"
                "same-different-selection-item-bank.csv"
            )
            path = base / corpus
            if path.resolve() != path or not path.is_file() or path.is_symlink():
                raise SystemExit(f"Need a real SDS item bank: {corpus}")
            data[corpus] = digest(path)
        if a.action == "eval" and a.experiment:
            experiment_path = ROOT / "configs/experiments" / a.experiment
            if experiment_path.is_file() and "theory-of-mind-images" in experiment_path.read_text():
                corpus = (
                    f"{a.version}/corpus/theory-of-mind/"
                    "theory-of-mind-item-bank.csv"
                )
                path = base / corpus
                if path.resolve() != path or not path.is_file() or path.is_symlink():
                    raise SystemExit(f"Need a real Stories item bank: {corpus}")
                data[corpus] = digest(path)
        if a.pilot_size in ministral_pilots:
            from levante_bench.config import get_task_def
            from levante_bench.tasks.vocab import VocabDataset

            task = get_task_def("vocab", a.version, data_root=base.parent)
            dataset = VocabDataset(task_def=task, version=a.version, data_root=base.parent)
            names = {"manifest.csv"}
            for i in range(5):
                names.update(str(Path(p).relative_to(base)) for p in dataset[i]["option_image_paths"])
            data = {name: data[name] for name in sorted(names)}
        if a.action == "eval" and (
            not re.fullmatch(r"[\w-]+\.yaml", a.experiment or "")
            or "configs/experiments/" + a.experiment not in files
        ):
            parser.error("specify a tracked --experiment FILE.yaml")
    partition, constraint = PROFILES[a.profile]
    if ministral and a.profile == "16gb":
        constraint = constraint.replace("GPU_CC:7.0|", "")
    if is_8b:
        constraint = "(GPU_MEM:40GB)&(GPU_CC:8.0|GPU_CC:8.6)"
    if is_14b and a.profile == "48gb":
        constraint = f"({constraint})&(GPU_CC:8.0|GPU_CC:8.6|GPU_CC:8.9|GPU_CC:9.0)"
    minutes = {"probe": 5, "setup": 60, "smoke": 10, "pilot": 30, "eval": 120}[a.action]
    if large and a.action == "pilot":
        minutes = 60
    if a.action == "eval" and a.experiment in VOCAB_27B:
        minutes = 240
    if a.action == "eval" and a.experiment in TASK_MINUTES:
        minutes = TASK_MINUTES[a.experiment]
    if ministral_eval or a.experiment == "sherlock_gemma4_26b.yaml":
        minutes = 60 if a.split_runs or str(a.experiment).endswith(("_baseline.yaml", "_forced.yaml")) else 360
    if a.action == "eval" and a.experiment in QWEN9B_MINUTES:
        minutes = QWEN9B_MINUTES[a.experiment]
    if (
        a.action == "eval"
        and a.experiment == "sherlock_qwen35_9b_en_theory-of-mind-images_paperseeds.yaml"
    ):
        # Ten 37-item runs with scene pictures and thinking: about 100 minutes.
        minutes = 180
    if (
        a.action == "eval"
        and (a.experiment or "").startswith("sherlock_math_fix_")
        and (a.experiment or "").endswith("_egma-math.yaml")
    ):
        minutes = 60
    if (
        a.action == "eval"
        and (a.experiment or "").startswith("sherlock_math_rerun_")
        and (a.experiment or "").endswith("_egma-math.yaml")
    ):
        name = a.experiment or ""
        ten = "_10x_" in name
        if any(tag in name for tag in ("27b", "26b", "31b", "38b")):
            minutes = 600 if ten else 240
        elif "14b" in name:
            minutes = 360 if ten else 120
        else:
            minutes = 240 if ten else 60
        if "topup_qwen35_9b_de" in name:
            # Seven German runs took about an hour each; 4 hours already timed out.
            minutes = 720
    if a.action == "eval" and a.experiment == "sherlock_qwen35_4b_rerun.yaml":
        # Six tasks, one question at a time, with thinking: about 650 answers.
        minutes = 480
    if a.action == "eval" and (a.experiment or "").startswith("sherlock_qwen_fix_"):
        # One six-task paper replicate, one question at a time, with thinking.
        name = a.experiment or ""
        if "27b" in name:
            minutes = 960
        elif "9b" in name:
            minutes = 720
        elif "4b" in name:
            minutes = 480
        else:
            minutes = 360
    if a.action == "eval" and a.experiment in SDS_PAIR_EXPERIMENTS:
        # Two card orders with short answers take minutes, not hours.
        minutes = 60 if a.experiment.endswith("_notidentical.yaml") else 360
        if a.experiment.endswith("_think2048.yaml"):
            # Ten boards, about three times slower per answer than the 512 budget.
            minutes = 180
        elif a.experiment in SDS_PAIR_EXPERIMENTS and a.experiment not in {
            "sherlock_sds_qwen35_27b.yaml",
            "sherlock_sds_qwen35_27b_chat_norestate.yaml",
            "sherlock_sds_qwen35_27b_game_chat_norestate.yaml",
            "sherlock_sds_gemma4_31b.yaml",
            "sherlock_sds_gemma4_31b_chat_norestate.yaml",
            "sherlock_sds_gemma4_31b_game_chat_norestate.yaml",
            "sherlock_sds_gemma4_31b_chat_norestate_someway.yaml",
        }:
            # Two card orders: Gemma 4 31B took 44 minutes for ten.
            minutes = 180
        if "orders10" in (a.experiment or ""):
            # Ten card orders are about five times the two-order jobs.
            name = a.experiment or ""
            minutes = 480 if any(tag in name for tag in ("27b", "26b", "31b", "38b")) else 360
    opts = ["sbatch", "--parsable", "--job-name=lb-" + a.action, f"--time={minutes}"]
    if a.split_runs:
        opts.append("--array=1-10")
    if a.after:
        opts.append(f"--dependency=afterok:{a.after}")
    if a.action == "setup":
        opts += ["-p", "normal", "-c", "4", "--mem=16G"]
    else:
        ram = 96 if large else (16 if partition == "dev" else 32)
        if is_8b or is_14b:
            ram = 64
        if (a.experiment or "").startswith("sherlock_internvl35_38b_"):
            ram = 160
        if (a.experiment or "").startswith("sherlock_qwen35_9b_"):
            ram = 64
        if (a.experiment or "").startswith("sherlock_qwen_fix_"):
            name = a.experiment or ""
            if "27b" in name:
                ram = 96
            elif "9b" in name:
                ram = 64
        if (a.experiment or "").startswith("sherlock_math_rerun_"):
            name = a.experiment or ""
            if "38b" in name:
                ram = 160
            elif any(tag in name for tag in ("27b", "26b", "31b")):
                ram = 96
            elif any(tag in name for tag in ("9b", "14b")):
                ram = 64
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
        a.experiment or a.pilot_size or ("ministral" if a.ministral else "-"),
    ]
    commit = run("git", "rev-parse", "HEAD", capture=True).strip()
    print(commit, len(files), "source files;", len(data), "asset files", flush=True)
    print(shlex.join(opts), flush=True)
    if not a.submit:
        print("Preview only. No network or writes.", *files, *data, sep="\n")
        return
    path = remote(
        'mkdir -p "$keep/runs" "$keep/logs"; mktemp -d "$keep/runs/run.XXXXXXXXXX"',
        capture=True,
    ).strip()
    if not re.fullmatch(re.escape(KEEP) + r"/runs/run\.[A-Za-z0-9]+", path):
        parser.error("Unexpected snapshot path")
    print("Snapshot:", path, flush=True)
    upload(ROOT, files, path)
    if data:
        remote('mkdir -p "$1/data/assets"', path)
        previous = None
        if a.reuse:
            previous = remote(
                'for base in "$keep/runs" "$SCRATCH/levante-bench/runs"; do '
                'd="$base/$1/data/assets"; if [[ -d $d ]]; then echo "$d"; exit 0; fi; '
                'done; echo "missing snapshot: $1" >&2; exit 1',
                a.reuse,
                capture=True,
            ).strip()
            if not re.fullmatch(
                r"/[\w./-]+/run\.[A-Za-z0-9]+/data/assets", previous
            ):
                parser.error("Unexpected reuse path")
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
        'cd "$1"; shift; exec sbatch --output="$keep/logs/%j.log" --open-mode=append "$@"',
        path,
        *opts[1:],
    )


if __name__ == "__main__":
    main()
