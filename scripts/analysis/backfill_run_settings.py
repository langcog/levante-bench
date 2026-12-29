"""Add documented generation settings to saved runs' metadata.json.

Only records what a launch record states: a fetched Sherlock job config
(experiment.yaml) or a 3090 launch log line naming the run label. Settings that
came from defaults without a record are left out. For Qwen3.5 runs it also
records the share of saved answers that show the 512-token thinking cutoff.

Dry run by default; pass --write to update the files.

    python3 scripts/analysis/backfill_run_settings.py results/v1 [more dirs] [--write]
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import sys
from pathlib import Path

import yaml

csv.field_size_limit(sys.maxsize)
CUTOFF_MARKER = "Considering the limited time by the user"
TASKS = ("egma-math", "matrix-reasoning", "mental-rotation", "theory-of-mind", "trog", "vocab")
SETTING_KEYS = ("max_new_tokens", "thinking_budget", "use_json_format", "dtype", "attn_implementation")
LOG_DIRS = (Path("logs"),)
SHERLOCK_RESULTS = Path.home() / "levante-sherlock-results"


def log_records(extra_logs: list[Path]) -> dict[str, dict]:
    """run label -> settings stated on its launch line, plus the log file."""
    records: dict[str, dict] = {}
    files = [f for d in LOG_DIRS for f in sorted(d.glob("*.log"))] + extra_logs
    for path in files:
        for line in path.read_text(errors="replace").splitlines():
            label = re.search(r"\b(?:run_label|label)=(\S+?)(?:\s|$)", line)
            if not label or "===" not in line:
                continue
            stated = {
                key: int(value)
                for key, value in re.findall(r"\b(max_new_tokens|thinking_budget)=(\d+)", line)
            }
            entry = records.setdefault(label.group(1), {"sources": [], "stated": []})
            entry["sources"].append(path.name)
            entry["stated"].append(stated)
    return records


def sherlock_record(run_group: str) -> tuple[dict, str] | None:
    job = re.match(r"job(\d+)", run_group or "")
    if not job:
        return None
    config = SHERLOCK_RESULTS / job.group(1) / "experiment.yaml"
    if not config.exists():
        return None
    model = (yaml.safe_load(config.read_text()) or {}).get("models", [{}])[0]
    return {k: model[k] for k in SETTING_KEYS if k in model}, f"sherlock job {job.group(1)} experiment.yaml"


def cutoff_share(run_dir: Path) -> dict | None:
    answers = cut = 0
    for task in TASKS:
        path = run_dir / f"{task}.csv"
        if not path.exists():
            continue
        with path.open(errors="replace") as handle:
            for row in csv.DictReader(handle):
                answers += 1
                cut += CUTOFF_MARKER in (row.get("generated_text") or "")
    if not answers:
        return None
    return {"answers": answers, "cut_off": cut, "share": round(cut / answers, 4)}


def additions(meta_path: Path, logs: dict[str, dict]) -> dict:
    meta = json.loads(meta_path.read_text())
    new: dict = {}
    sources: dict = {}
    run_group = str(meta.get("run_group") or "")

    record = sherlock_record(run_group)
    if record:
        stated, source = record
        for key, value in stated.items():
            new[key] = value
            sources[key] = source
        new["launch_record"] = source

    if run_group in logs:
        entry = logs[run_group]
        # Only trust a setting every launch line for this label agrees on.
        keys = set().union(*entry["stated"]) if entry["stated"] else set()
        for key in sorted(keys):
            values = {s.get(key) for s in entry["stated"]}
            if len(values) == 1 and None not in values:
                new[key] = values.pop()
                sources[key] = "launch log " + ", ".join(sorted(set(entry["sources"])))
        new["launch_record"] = "launch log " + ", ".join(sorted(set(entry["sources"])))

    if meta.get("model") == "qwen35":
        share = cutoff_share(meta_path.parent)
        if share:
            new["thinking_cutoff_observed"] = share

    if sources:
        new["settings_source"] = sources
    return {k: v for k, v in new.items() if meta.get(k) != v}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--extra-log", action="append", type=Path, default=[])
    args = parser.parse_args()

    logs = log_records(args.extra_log)
    changed = documented = observed = 0
    for root in args.roots:
        for name in sorted(glob.glob(str(root / "**" / "metadata.json"), recursive=True)):
            path = Path(name)
            new = additions(path, logs)
            if not new:
                continue
            changed += 1
            documented += "settings_source" in new
            observed += "thinking_cutoff_observed" in new
            if args.write:
                meta = json.loads(path.read_text())
                meta.update(new)
                path.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
    verb = "updated" if args.write else "would update"
    print(f"{verb} {changed} metadata files: {documented} with documented settings, "
          f"{observed} with a Qwen3.5 cutoff share")


if __name__ == "__main__":
    main()
