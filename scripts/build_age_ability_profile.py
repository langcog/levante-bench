#!/usr/bin/env python3
"""Build age->mean IRT ability (theta) profile from LEVANTE child scores.

Reads data/responses/<version>/scores.csv (one row per run: task_id, run_id,
score, score_type, age, dataset), keeps the IRT ability scores, bins by rounded
age in whole years and writes shared/persona/age_task_ability.json:

    { "<task_id>": { "<ageYears>": { "theta": float, "n": int }, ... }, ... }

Also writes shared/persona/age_task_ability_by_country.json:

    { "<country>": { "<task_id>": { "<ageYears>": { "theta", "n" }, ... }, ... }, ... }

scores.csv holds the official LEVANTE scores, so it covers every scored run,
including children under 5. Vocab is scored with one model per language, so its
pooled (not by-country) rows average over language-specific scales.

Usage:
    python scripts/build_age_ability_profile.py
    python scripts/build_age_ability_profile.py --version v2
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))
from site_country import SITE_TO_COUNTRY, site_to_country  # noqa: E402

MIN_RUNS_DEFAULT = 15
DEFAULT_RESPONSES_VERSION = "v3"

INCLUDED_TASKS = {
    "egma-math",
    "matrix-reasoning",
    "mental-rotation",
    "theory-of-mind",
    "trog",
    "vocab",
    "hearts-and-flowers",
    "same-different-selection",
    "memory-game",
}


def _write_profile(path: Path, profile: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(profile, indent=2) + "\n")


def main() -> None:
    here = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--version",
        default=DEFAULT_RESPONSES_VERSION,
        help=f"data/responses/<version> (default: {DEFAULT_RESPONSES_VERSION})",
    )
    ap.add_argument("--scores", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=here / "shared" / "persona" / "age_task_ability.json")
    ap.add_argument(
        "--out-by-country",
        type=Path,
        default=here / "shared" / "persona" / "age_task_ability_by_country.json",
    )
    ap.add_argument("--min-runs", type=int, default=MIN_RUNS_DEFAULT)
    args = ap.parse_args()
    if args.scores is None:
        args.scores = here / "data" / "responses" / args.version / "scores.csv"

    # (task_id, ageYears) -> list of theta
    agg: dict[tuple[str, int], list[float]] = defaultdict(list)
    # (country, task_id, ageYears) -> list of theta
    agg_c: dict[tuple[str, str, int], list[float]] = defaultdict(list)

    seen: set[tuple[str, str]] = set()
    with args.scores.open(newline="") as f:
        for row in csv.DictReader(f):
            task = row.get("task_id")
            if task not in INCLUDED_TASKS or row.get("score_type") != "ability":
                continue
            run = (task, row.get("run_id", "").strip())
            if not run[1] or run in seen:
                continue
            try:
                theta = float(row["score"])
                age_years = int(round(float(row["age"])))
            except (TypeError, ValueError, KeyError):
                continue
            seen.add(run)
            agg[(task, age_years)].append(theta)
            country = site_to_country(row.get("dataset"))
            if country:
                agg_c[(country, task, age_years)].append(theta)

    profile: dict[str, dict[str, dict]] = defaultdict(dict)
    for (task, age_years), thetas in sorted(agg.items()):
        if len(thetas) < args.min_runs:
            continue
        mean_theta = sum(thetas) / len(thetas)
        profile[task][str(age_years)] = {
            "theta": round(mean_theta, 4),
            "n": len(thetas),
        }

    by_country: dict[str, dict[str, dict[str, dict]]] = defaultdict(lambda: defaultdict(dict))
    for (country, task, age_years), thetas in sorted(agg_c.items()):
        if len(thetas) < args.min_runs:
            continue
        mean_theta = sum(thetas) / len(thetas)
        by_country[country][task][str(age_years)] = {
            "theta": round(mean_theta, 4),
            "n": len(thetas),
        }

    out_global = dict(sorted(profile.items()))
    out_country = {
        "_meta": {
            "site_to_country": SITE_TO_COUNTRY,
            "min_runs": args.min_runs,
            "responses_version": args.version,
            "scores": str(args.scores),
        },
        **{c: dict(sorted(tasks.items())) for c, tasks in sorted(by_country.items())},
    }

    _write_profile(args.out, out_global)
    _write_profile(args.out_by_country, out_country)
    n_cells = sum(len(v) for v in profile.values())
    n_country = sum(len(ages) for tasks in by_country.values() for ages in tasks.values())
    print(
        f"wrote {args.out} ({n_cells} age/task cells across {len(profile)} tasks with IRT ability)"
    )
    print(
        f"wrote {args.out_by_country} ({n_country} country/age/task cells "
        f"across {len(by_country)} countries)"
    )


if __name__ == "__main__":
    main()
