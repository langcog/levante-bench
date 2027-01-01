"""Fetch finished Qwen-fix jobs and publish complete runs.

Reads job IDs from logs/qwen_fix_jobs_2026-12-31.tsv. A run is published
only after the job exits 0 and the run folder has all six task files with
the expected item counts. Markers stay in logs/qwen_fix_published/.

Makes one pass. Run it again for later jobs, but not in a loop: Sherlock's rules for
automated tools forbid unattended polling.
"""

from __future__ import annotations

import csv
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
JOBS = ROOT / "logs/qwen_fix_jobs_2026-12-31.tsv"
STAGE = ROOT / "results/v1_qwen_fix"
MARKERS = ROOT / "logs/qwen_fix_published"
EXPECTED = {
    "egma-math": 179,
    "matrix-reasoning": 80,
    "mental-rotation": 83,
    "theory-of-mind": 37,
    "trog": 99,
    "vocab": 170,
}


def completed_jobs() -> set[str]:
    out = subprocess.check_output(
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            "sherlock",
            "sacct -u $USER --starttime 2026-12-31T11:40:00 "
            "--format=JobID,State,ExitCode -n -X | "
            "awk '$2==\"COMPLETED\" && $3==\"0:0\" {print $1}'",
        ],
        text=True,
    )
    return set(out.split())


def complete_run(dest: Path):
    found = []
    for summary in dest.glob("eval/v1/*/*/????/summary.csv"):
        run = summary.parent
        meta_path = run / "metadata.json"
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text())
        if (
            meta.get("batch_size") != 1
            or meta.get("max_new_tokens") != 1024
            or meta.get("thinking_budget") != 512
        ):
            continue
        if any(
            not (run / f"{task}.csv").exists()
            or len(list(csv.DictReader(open(run / f"{task}.csv")))) != n
            for task, n in EXPECTED.items()
        ):
            continue
        found.append((run, meta))
    if not found:
        return None
    found.sort(key=lambda item: item[0].name)
    return found[-1]


def publish_once() -> int:
    rows = []
    for line in JOBS.read_text().splitlines()[1:]:
        job, _experiment, replicate, _snapshot = line.split("\t")
        rows.append((job, int(replicate)))
    done = completed_jobs()
    published = 0
    MARKERS.mkdir(parents=True, exist_ok=True)
    for job, replicate in rows:
        marker = MARKERS / job
        if marker.exists() or job not in done:
            continue
        proc = subprocess.run(
            ["python3", "scripts/sherlock/launch.py", "fetch", str(job)],
            cwd=ROOT,
            text=True,
            capture_output=True,
        )
        if proc.returncode != 0:
            print("fetch failed", job, flush=True)
            continue
        picked = complete_run(Path.home() / "levante-sherlock-results" / job)
        if picked is None:
            print("incomplete", job, flush=True)
            continue
        run, meta = picked
        out = STAGE / meta["model_label"] / f"{replicate:04d}"
        if out.exists():
            shutil.rmtree(out)
        shutil.copytree(run, out)
        marker.write_text(meta["model_label"] + "\n")
        published += 1
        print("staged", job, meta["model_label"], f"{replicate:04d}", flush=True)
    if published:
        subprocess.run(
            [
                "gsutil",
                "-m",
                "rsync",
                "-r",
                str(STAGE),
                "gs://levante-bench/results/v1_qwen_fix",
            ],
            check=False,
        )
        print("uploaded", published, flush=True)
    remaining = sum(1 for job, _ in rows if not (MARKERS / job).exists())
    print("remaining", remaining, flush=True)
    return remaining


if __name__ == "__main__":
    publish_once()
