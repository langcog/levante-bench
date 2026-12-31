"""Run Gemma 4 math once per prompt-fix condition and write per-item CSVs.

From the repo root:

    PYTHONPATH=src .venv/bin/python scripts/analysis/math_fix_ablation.py
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

from levante_bench.data.schema import TaskDef
from levante_bench.runtime import load_model, run_trials
from levante_bench.tasks.egma_math_manifest import EgmaMathDataset


CONDITIONS = (
    ("en", "none"),
    ("en", "ns_id"),
    ("en", "counting"),
    ("en", "ns_comp"),
    ("en", "spell"),
    ("en", "all"),
    ("de", "none"),
    ("de", "i18n"),
    ("de", "all"),
)

SMOKE_UIDS = (
    "math_identify_23",
    "ns-number-identification-1",
    "counting-3",
    "ns-num-comp-2",
    "counting-afc-2",
)


def _dataset(language: str, data_root: Path) -> EgmaMathDataset:
    task_def = TaskDef(
        task_id="egma-math",
        benchmark_name="Math",
        internal_name="egma-math",
        corpus_file="math-item-bank.csv",
        prompt_language=language,
    )
    return EgmaMathDataset(task_def=task_def, version="v1", data_root=data_root)


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "item_uid",
        "trial_type",
        "generated_text",
        "predicted_label",
        "predicted_value",
        "correct_label",
        "target_value",
        "is_correct",
        "parse_method",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/math_prompt_fixes/gemma4-E4B-it"),
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--condition",
        action="append",
        default=[],
        help="Optional language:fixes pair, repeatable. Default: the full set.",
    )
    args = parser.parse_args()

    conditions = CONDITIONS
    if args.condition:
        parsed = []
        for item in args.condition:
            language, fixes = item.split(":", 1)
            parsed.append((language, fixes))
        conditions = tuple(parsed)

    model = load_model("gemma4", model_overrides={"size": "E4B-it"}, device=args.device)
    for language, fixes in conditions:
        os.environ["LEVANTE_MATH_FIXES"] = fixes
        dataset = _dataset(language, args.data_root)
        trials = [dataset[i] for i in range(len(dataset))]
        if args.smoke:
            trials = [trial for trial in trials if trial["item_uid"] in SMOKE_UIDS]
        print(f"RUN {language} {fixes} n={len(trials)}", flush=True)
        results = run_trials(model, trials, task_id="egma-math")
        by_uid = {trial["item_uid"]: trial for trial in trials}
        rows = []
        correct = 0
        for result in results:
            trial = by_uid[result["item_uid"]]
            row = {
                "item_uid": result["item_uid"],
                "trial_type": trial["trial_type"],
                "generated_text": result.get("generated_text"),
                "predicted_label": result.get("predicted_label"),
                "predicted_value": result.get("predicted_value"),
                "correct_label": result.get("correct_label"),
                "target_value": result.get("target_value"),
                "is_correct": result.get("is_correct"),
                "parse_method": result.get("parse_method"),
            }
            rows.append(row)
            correct += int(bool(result.get("is_correct")))
        suffix = "smoke" if args.smoke else "full"
        out = args.output_dir / f"{language}_{fixes}_{suffix}.csv"
        _write_csv(out, rows)
        acc = correct / len(rows) if rows else 0.0
        print(f"DONE {language} {fixes} acc={acc:.3f} wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
