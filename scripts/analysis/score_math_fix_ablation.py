"""Score InternVL 8B math-fix ablation runs against their baselines.

Reads fetched Sherlock CSVs and writes summary tables under
results/math_prompt_fixes/.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FETCH = Path.home() / "levante-sherlock-results"
OUT = ROOT / "results" / "math_prompt_fixes" / "internvl35-8B"
MANIFEST = ROOT / "data" / "assets" / "manifest.csv"

JOBS = {
    "57520425": ("en", "none"),
    "57520526": ("en", "ns_id"),
    "57520525": ("en", "counting"),
    "57520528": ("en", "ns_comp"),
    "57520527": ("en", "spell"),
    "57520531": ("en", "all"),
    "57520529": ("de", "none"),
    "57520532": ("de", "i18n"),
    "57520530": ("de", "all"),
}

AFFECTED = {
    "ns_id": {"Non-symbolic Number Identification"},
    "counting": {"Counting"},
    "ns_comp": {"Non-symbolic Number Comparison"},
    "spell": {"Number Identification"},
    "i18n": {
        "Counting",
        "Counting AFC",
        "Non-symbolic Number Identification",
        "Non-symbolic Number Comparison",
        "Number Identification",
        "Number Comparison",
        "Missing Number",
        "Addition",
        "Subtraction",
        "Multiplication",
        "Fraction",
    },
}


def _find_csv(job: str) -> Path:
    matches = list((FETCH / job).rglob("egma-math.csv"))
    if len(matches) != 1:
        raise FileNotFoundError(f"{job}: expected one egma-math.csv, found {matches}")
    return matches[0]


def _trial_types() -> dict[str, str]:
    out: dict[str, str] = {}
    with MANIFEST.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("task") == "egma-math":
                out[row["item_uid"]] = row["trial_type"]
    return out


def _read_run(job: str, types: dict[str, str]) -> list[dict]:
    rows = []
    with _find_csv(job).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            uid = row["item_uid"]
            rows.append(
                {
                    "item_uid": uid,
                    "trial_type": types.get(uid, ""),
                    "is_correct": str(row.get("is_correct", "")).lower() == "true",
                    "parse_method": row.get("parse_method", ""),
                    "predicted_label": row.get("predicted_label", ""),
                    "predicted_value": row.get("predicted_value", ""),
                }
            )
    return rows


def _acc(rows: list[dict], types: set[str] | None = None) -> tuple[float, int, int]:
    chosen = [r for r in rows if types is None or r["trial_type"] in types]
    n = len(chosen)
    c = sum(r["is_correct"] for r in chosen)
    return (c / n if n else 0.0, c, n)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    types = _trial_types()
    runs = {job: _read_run(job, types) for job in JOBS}

    overall_path = OUT / "overall.csv"
    with overall_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "job",
                "language",
                "condition",
                "n",
                "correct",
                "accuracy",
                "unparsed",
                "delta_vs_baseline",
            ],
        )
        writer.writeheader()
        baselines = {}
        for job, (language, condition) in JOBS.items():
            acc, correct, n = _acc(runs[job])
            unparsed = sum(
                1
                for row in runs[job]
                if not row["predicted_label"] and not row["predicted_value"]
            )
            if condition == "none":
                baselines[language] = acc
            writer.writerow(
                {
                    "job": job,
                    "language": language,
                    "condition": condition,
                    "n": n,
                    "correct": correct,
                    "accuracy": f"{acc:.4f}",
                    "unparsed": unparsed,
                    "delta_vs_baseline": "",
                }
            )

    # rewrite with deltas now that baselines are known
    rows = list(csv.DictReader(overall_path.open(encoding="utf-8")))
    with overall_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            base = baselines[row["language"]]
            row["delta_vs_baseline"] = f"{float(row['accuracy']) - base:.4f}"
            writer.writerow(row)

    affected_path = OUT / "affected.csv"
    with affected_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "language",
                "condition",
                "scope",
                "n",
                "correct",
                "accuracy",
                "baseline_accuracy",
                "delta",
            ],
        )
        writer.writeheader()
        comparisons = [
            ("en", "ns_id", "57520425", "57520526"),
            ("en", "counting", "57520425", "57520525"),
            ("en", "ns_comp", "57520425", "57520528"),
            ("en", "spell", "57520425", "57520527"),
            ("en", "all", "57520425", "57520531"),
            ("de", "i18n", "57520529", "57520532"),
            ("de", "all", "57520529", "57520530"),
        ]
        for language, condition, base_job, job in comparisons:
            scopes = [("all items", None)]
            if condition in AFFECTED:
                scopes.append(("affected items", AFFECTED[condition]))
            elif condition == "all":
                affected = set().union(*AFFECTED.values())
                scopes.append(("affected items", affected))
            for scope, type_set in scopes:
                acc, correct, n = _acc(runs[job], type_set)
                base_acc, _, _ = _acc(runs[base_job], type_set)
                writer.writerow(
                    {
                        "language": language,
                        "condition": condition,
                        "scope": scope,
                        "n": n,
                        "correct": correct,
                        "accuracy": f"{acc:.4f}",
                        "baseline_accuracy": f"{base_acc:.4f}",
                        "delta": f"{acc - base_acc:.4f}",
                    }
                )

    by_type_path = OUT / "by_type.csv"
    with by_type_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["job", "language", "condition", "trial_type", "n", "correct", "accuracy"],
        )
        writer.writeheader()
        for job, (language, condition) in JOBS.items():
            grouped: dict[str, list[dict]] = defaultdict(list)
            for row in runs[job]:
                grouped[row["trial_type"]].append(row)
            for trial_type, group in sorted(grouped.items()):
                acc, correct, n = _acc(group)
                writer.writerow(
                    {
                        "job": job,
                        "language": language,
                        "condition": condition,
                        "trial_type": trial_type,
                        "n": n,
                        "correct": correct,
                        "accuracy": f"{acc:.4f}",
                    }
                )

    print(overall_path)
    print(affected_path)
    print(by_type_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
