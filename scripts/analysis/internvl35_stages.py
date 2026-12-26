#!/usr/bin/env python3
"""Compare InternVL3.5 training stages on accuracy and on children's errors.

Reads option-scored runs from results/internvl35_stages/v1/ and writes, for each
model size, three tables to results/internvl35_stages/analysis/:

  <size>_items.csv        right or wrong on each item, raw and letter-corrected
  <size>_accuracy.csv     raw and letter-corrected accuracy per stage and task
  <size>_vs_children.csv  difficulty match, and how often the model's wrong
                          answer is children's most common wrong answer

Letter correction subtracts each letter's mean score over a task, so a stage
that prefers one letter whatever the question gets no credit for it.

Run from the repo root:
  PYTHONPATH=src .venv/bin/python scripts/analysis/internvl35_stages.py --size 1B
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from levante_bench.config import get_task_def
from levante_bench.data.loaders import load_human_proportions
from levante_bench.tasks import get_task_dataset

STAGES = ["Pretrained", "Instruct", "MPO", "Final"]
TASKS = ["egma-math", "matrix-reasoning", "mental-rotation", "theory-of-mind", "trog", "vocab"]
# Tasks with more than two options and enough items matched to the child data.
CHILD_TASKS = ["egma-math", "matrix-reasoning", "trog", "vocab"]
ROOT = Path("results/internvl35_stages")
FORCED = "choice_binary_logits_forced"


def parse_scores(text: str) -> dict[str, float]:
    return {k: float(v) for k, v in re.findall(r"(\w+):(-?[\d.]+)", str(text))}


def load_run(size: str, stage: str, task: str) -> pd.DataFrame:
    """Option-scored rows of one run, with raw and letter-corrected scores."""
    rows = pd.read_csv(ROOT / "v1" / f"internvl35-{size}-{stage}" / f"{task}.csv")
    rows["n_rows"] = len(rows)
    rows = rows[rows["parse_method"] == FORCED].copy()
    rows["scores"] = rows["parse_raw_candidate"].map(parse_scores)
    letter_mean = pd.DataFrame(rows["scores"].tolist()).mean()
    rows["corrected"] = rows["scores"].map(lambda s: {k: v - letter_mean[k] for k, v in s.items()})
    rows["corrected_label"] = rows["corrected"].map(lambda s: max(s, key=s.get))
    return rows


def accuracy_row(rows: pd.DataFrame) -> dict:
    top_two = rows["scores"].map(lambda s: sorted(s.values())[-2:])
    return {
        "items": rows["n_rows"].iloc[0],
        "option_scored": len(rows),
        "guessing": rows["scores"].map(lambda s: 1 / len(s)).mean(),
        "accuracy": (rows["predicted_label"] == rows["correct_label"]).mean(),
        "accuracy_corrected": (rows["corrected_label"] == rows["correct_label"]).mean(),
        "top_letter_share": rows["predicted_label"].value_counts(normalize=True).iloc[0],
        "near_ties": int(top_two.map(lambda v: v[1] - v[0] <= 0.125).sum()),
    }


def normalize(option: object) -> str:
    return re.sub(r"[^a-z0-9.]", "", re.sub(r"\.webp$", "", str(option).lower()))


def child_items(task: str) -> dict[str, dict[str, float]]:
    """trial_id -> share of children choosing each letter.

    Item ids differ between the corpus and the child data, so items are matched
    on their set of options. Option sets used by two items are left out.
    """
    data = Path("data")
    task_def = get_task_def(
        task, "v1", data_root=data, task_overrides={"true_random_option_order": False}
    )
    by_options, repeated = {}, set()
    for item in load_human_proportions(task_def.human_response_path).values():
        shares = dict(zip(map(normalize, item["canonical_options"]), item["proportions"]))
        shares.pop("", None)
        key = frozenset(shares)
        if key in by_options:
            repeated.add(key)
        by_options[key] = shares

    matched = {}
    dataset = get_task_dataset(task)(task_def=task_def, version="v1", data_root=data)
    for i in range(len(dataset)):
        trial = dataset[i]
        options = [normalize(o) for o in trial["options"]]
        key = frozenset(options)
        if len(key) == len(options) > 2 and key in by_options and key not in repeated:
            shares = by_options[key]
            matched[trial["trial_id"]] = {
                str(label): shares[o] for label, o in zip(trial["option_labels"], options)
            }
    return matched


def child_row(rows: pd.DataFrame, children: dict[str, dict[str, float]], rng) -> dict:
    """Compare one run's letter-corrected answers with children's answers."""
    margins, child_accuracy = [], []
    errors = same = 0
    expected = 0.0
    # Some math items are asked twice under one trial id; leave those out.
    rows = rows[~rows["trial_id"].duplicated(keep=False)]
    for row in rows[rows["trial_id"].isin(children)].itertuples():
        shares, correct = children[row.trial_id], row.correct_label
        wrong_scores = [v for k, v in row.corrected.items() if k != correct]
        margins.append(row.corrected[correct] - max(wrong_scores))
        child_accuracy.append(shares[correct])
        wrong = {k: v for k, v in shares.items() if k != correct}
        top = [k for k, v in wrong.items() if v == max(wrong.values())]
        # Items where children have no single most common error are skipped.
        if row.corrected_label != correct and len(top) == 1:
            errors += 1
            same += row.corrected_label == top[0]
            expected += 1 / len(wrong)

    pairs = pd.DataFrame({"margin": margins, "child": child_accuracy})
    boot = [
        pairs.sample(len(pairs), replace=True, random_state=rng).corr("spearman").iloc[0, 1]
        for _ in range(1000)
    ]
    low, high = np.nanquantile(boot, [0.025, 0.975])
    return {
        "matched_items": len(pairs),
        "difficulty_rho": pairs.corr("spearman").iloc[0, 1],
        "rho_low": low,
        "rho_high": high,
        "errors": errors,
        "same_as_children": same,
        "same_if_guessing": expected,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--size", default="1B")
    args = parser.parse_args()

    rng = np.random.RandomState(0)
    items, accuracy, children_rows = [], [], []
    for task in TASKS:
        children = child_items(task) if task in CHILD_TASKS else None
        for stage in STAGES:
            rows = load_run(args.size, stage, task)
            ids = {"size": args.size, "task_id": task, "stage": stage}
            accuracy.append(ids | accuracy_row(rows))
            items += [
                ids | {
                    "row": i,  # position in the run, as some trial ids repeat
                    "trial_id": r.trial_id,
                    "correct": r.predicted_label == r.correct_label,
                    "correct_corrected": r.corrected_label == r.correct_label,
                }
                for i, r in rows.iterrows()
            ]
            if children:
                children_rows.append(ids | child_row(rows, children, rng))

    out_dir = ROOT / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = [("items", items), ("accuracy", accuracy), ("vs_children", children_rows)]
    for name, table in tables:
        path = out_dir / f"{args.size}_{name}.csv"
        pd.DataFrame(table).to_csv(path, index=False)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
