#!/usr/bin/env python3
"""Can the pair-matching items of same-different selection be scored by rule?

A pair is right if the two cards share a feature that varies on that board and
the child has not already chosen that pair. Features come from the card names,
e.g. med-green-circle-3-striped.

Run from the repo root: python scripts/analysis/sds_children.py
Writes results/analysis/sds_children_{items,first_match}.csv.
"""

from __future__ import annotations

import ast
from itertools import combinations
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "results" / "analysis"
FEATURES = ["size", "color", "shape", "number", "texture"]
PAIR_GROUPS = ["2match", "3match", "4match"]


def card(name: str) -> dict[str, str]:
    size, color, shape, *rest = name.split("-")
    number = [x for x in rest if x.isdigit()]
    texture = [x for x in rest if not x.isdigit()]
    return {
        "size": size, "color": color, "shape": shape,
        "number": number[0] if number else "1", "texture": texture[0] if texture else "solid",
    }


def names(text: object) -> tuple[str, ...]:
    if not isinstance(text, str) or not text.startswith("{"):
        return ()
    return tuple(sorted(ast.literal_eval(text).values()))


def shared(pair: tuple[str, ...], board: tuple[str, ...]) -> tuple[str, ...]:
    cards = [card(c) for c in board]
    a, b = card(pair[0]), card(pair[1])
    return tuple(f for f in FEATURES if a[f] == b[f] and len({c[f] for c in cards}) > 1)


def load_children() -> tuple[pd.DataFrame, pd.DataFrame]:
    """All same-different trials, and the pair choices scored by rule."""
    cols = ["task_id", "run_id", "trial_number", "item_uid", "item_group", "correct", "original_correct",
            "response", "distractors", "age", "site"]
    d = pd.read_csv(REPO_ROOT / "data" / "responses" / "v1" / "trials.csv", usecols=cols, low_memory=False)
    d = d[d["task_id"] == "same-different-selection"].copy()
    d["pair"], d["board"] = d["response"].map(names), d["distractors"].map(names)
    pairs = d[d["item_group"].isin(PAIR_GROUPS) & (d["pair"].map(len) == 2) & (d["board"].map(len) > 2)].copy()
    pairs = pairs.sort_values(["run_id", "trial_number"])
    pairs["shared"] = [shared(p, b) for p, b in zip(pairs["pair"], pairs["board"])]
    pairs["no_match"] = pairs["shared"].map(len) == 0
    pairs["repeat"] = pairs.duplicated(["run_id", "board", "pair"])
    pairs["rule_correct"] = ~pairs["no_match"] & ~pairs["repeat"]
    return d, pairs


def main() -> None:
    d, pairs = load_children()
    items = d.groupby(["item_group", "item_uid"]).agg(trials=("correct", "size"), accuracy=("correct", "mean"))
    by_rule = pairs.assign(
        agrees=pairs["rule_correct"] == pairs["correct"].astype(bool),
        agrees_original=pairs["rule_correct"] == pairs["original_correct"].astype(bool),
    ).groupby(["item_group", "item_uid"])[["rule_correct", "agrees", "agrees_original", "no_match", "repeat"]].mean()
    items = items.join(by_rule).reset_index()

    first = pairs[pairs["item_uid"].str.endswith("choice1") & (pairs["shared"].map(len) == 1)].copy()
    first["feature"] = first["shared"].str[0]
    first["offered"] = first["board"].map(
        lambda b: sorted({f for p in combinations(b, 2) for f in shared(p, b)})
    )
    first["even_split"] = 1 / first["offered"].map(len)
    first["age_group"] = pd.cut(first["age"], [5, 7, 9, 11, 15], right=False, labels=["5-6", "7-8", "9-10", "11-14"]).astype(object)
    rows = []
    for feature in FEATURES:
        f = first[first["offered"].map(lambda o, x=feature: x in o)]
        for kind, groups in [("all", [("all", f)]), ("age", f.groupby("age_group")), ("site", f.groupby("site"))]:
            for group, g in groups:
                rows.append({
                    "feature": feature, "kind": kind, "group": group, "choices": len(g),
                    "chosen_first": (g["feature"] == feature).mean(), "even_split": g["even_split"].mean(),
                })
    first_match = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    items.to_csv(OUT_DIR / "sds_children_items.csv", index=False)
    first_match.to_csv(OUT_DIR / "sds_children_first_match.csv", index=False)
    print(items.round(3).to_string(index=False))
    print(first_match[first_match["kind"] != "site"].round(2).to_string(index=False))
    wrong = pairs[pairs["rule_correct"] != pairs["correct"].astype(bool)]
    print("rule and data disagree:", len(wrong), "of", len(pairs), "| of which repeats:", round(wrong["repeat"].mean(), 3))


if __name__ == "__main__":
    main()
