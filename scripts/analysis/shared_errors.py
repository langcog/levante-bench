#!/usr/bin/env python3
"""Compare which wrong answers models and children choose, given an error.

From repo root: python scripts/analysis/shared_errors.py

Only wrong answers are compared, so overall accuracy does not enter. For each
item with exactly three wrong options, the errors of a group (models or
children) give a share for each wrong option. Two groups are compared by

- ``top_agree``: how often they share the most common wrong option (ties split
  the credit; 1/3 by chance), and
- ``r``: the correlation of wrong-option shares over items and options
  (0 by chance).

Intervals resample items. P-values permute the wrong options within each item.
Items need ``--min-child-error`` child error rate and ``--min-errors`` errors in
each group. Models are weighted equally: each model's trials on an item count as
10 runs, however many it had. Single models are tested with ``--min-errors-single``
because most have 10 runs, so a higher bar keeps only items they always miss.

Outputs (results/analysis/):
- shared_errors_counts.csv    error counts per item, wrong option and group
- shared_errors_coverage.csv  share of errors matched to a listed wrong option
- shared_errors_metrics.csv   one row per comparison
- shared_errors_splithalf.csv agreement between random halves of the children
"""

from __future__ import annotations

import argparse
import ast
import collections
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from estimate_model_age_equivalency_accuracy import parse_language  # noqa: E402
from estimate_model_irt_ability import canonical_uid  # noqa: E402

TASK_PREFIX = {
    "math": "egma-math",
    "matrix": "matrix-reasoning",
    "tom": "theory-of-mind",
    "trog": "trog",
    "vocab": "vocab",
}
TASKS = list(TASK_PREFIX.values())
# Scores 0% on every task, so the run is broken.
EXCLUDED_MODELS = ("molmo2-O-7B",)
SITES = {"pilot_mpieva_de": "Germany", "pilot_uniandes_co": "Colombia", "pilot_western_ca": "Canada"}
AGE_BINS = [5, 7, 9, 11, 15]
AGE_LABELS = ["5-6", "7-8", "9-10", "11-14"]
KEYS = ["task", "item", "option"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--version", default="v1")
    p.add_argument("--project-root", type=Path, default=Path("."))
    p.add_argument("--output-dir", default="results/analysis")
    p.add_argument("--min-child-error", type=float, default=0.10)
    p.add_argument("--min-errors", type=int, default=10)
    p.add_argument("--min-errors-single", type=int, default=3)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--n-split", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def normalize_option(text: object) -> str:
    """Lower-case option text; render MathML fractions as a/b."""
    s = str(text)
    if "<math" in s:
        frac = re.search(r"<mfrac>(.*?)</mfrac>", s, flags=re.S)
        if frac:
            whole = re.findall(r"<mn>(.*?)</mn>", s[: frac.start()], flags=re.S)
            s = " ".join([*whole, "/".join(re.findall(r"<mn>(.*?)</mn>", frac.group(1), flags=re.S))])
        else:
            s = " ".join(re.findall(r"<mn>(.*?)</mn>", s, flags=re.S))
    return re.sub(r"\s+", " ", s).strip().lower()


def model_size(name: str) -> float:
    """Billions of parameters from the model tag; inf for API models."""
    m = re.search(r"-E?(\d+(?:\.\d+)?)([BM])", name)
    if not m:
        return float("inf")
    return float(m.group(1)) * (1.0 if m.group(2) == "B" else 1e-3)


def load_models(version_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parsed model answers, and the wrong options of each item.

    results/v1 is the paper's runs and results/v1-1/v1 everything newer, plus copies
    of paper runs, so a model folder in v1-1 is used instead of the one in v1.
    """
    rows = []
    option_sets: dict[tuple[str, str], collections.Counter] = collections.defaultdict(collections.Counter)
    newer_dir = version_dir.with_name(f"{version_dir.name}-1") / version_dir.name
    folders = {p.name: p for d in (version_dir, newer_dir) for p in d.glob("*/")}
    for path in sorted(q for p in folders.values() for q in p.glob("*/cache/responses.json")):
        model = path.parents[2].name
        if model in EXCLUDED_MODELS or model.endswith("-tl"):
            continue
        for e in json.loads(path.read_text()).values():
            # Option-scored answers are not comparable with generated ones, and
            # runs before f91e441 had the image filename in the prompt.
            if e.get("parse_method") == "choice_binary_logits_forced":
                continue
            uid = str(e.get("item_uid", ""))
            task = TASK_PREFIX.get(uid.split("_")[0])
            options, correct = e.get("options"), e.get("correct_label")
            if task is None or not isinstance(options, list) or not isinstance(correct, str):
                continue
            labels = "ABCD"[: len(options)]
            if len(correct) != 1 or correct not in labels:
                continue
            options = [normalize_option(o) for o in options]
            item, answer = canonical_uid(uid), options[labels.index(correct)]
            option_sets[(task, item)][(answer, tuple(sorted(o for o in options if o != answer)))] += 1
            label = e.get("predicted_label")
            parsed = isinstance(label, str) and len(label) == 1 and label in labels
            rows.append((model, task, item, options[labels.index(label)] if parsed else None, answer))
    df = pd.DataFrame(rows, columns=["model", "task", "item", "option", "answer"])
    df["parsed"] = df["option"].notna()
    df["wrong"] = df["parsed"] & (df["option"] != df["answer"])
    df["language"] = df["model"].map(parse_language)
    df["size"] = df["model"].map(model_size)
    df["weight"] = 10.0 / df.groupby(["model", "task", "item"])["item"].transform("size")
    wrong = [
        (task, item, option)
        for (task, item), sets in option_sets.items()
        for option in sets.most_common(1)[0][0][1]
        if len(set(sets.most_common(1)[0][0][1])) == 3
    ]
    return df, pd.DataFrame(wrong, columns=KEYS)


def load_children(response_dir: Path) -> pd.DataFrame:
    cols = ["task_id", "user_id", "run_id", "site", "age", "item_uid", "item_group", "correct", "response"]
    df = pd.read_csv(response_dir / "trials.csv", usecols=cols, low_memory=False)
    df = df[df["task_id"].isin(TASKS) & df["response"].notna()].rename(columns={"task_id": "task"})
    df["item"] = df["item_uid"].map(canonical_uid)
    df["option"] = df["response"].map(normalize_option)
    df["wrong"] = df["correct"].astype(str).str.lower() != "true"
    df["site"] = df["site"].map(SITES)
    age = pd.to_numeric(df["age"], errors="coerce")
    df["age_band"] = pd.cut(age, AGE_BINS, right=False, labels=AGE_LABELS).astype(object)
    bands = []
    for task in TASKS:
        path = response_dir / "irt_models" / f"{task}_ability_scores.csv"
        if path.is_file():
            scores = pd.read_csv(path, usecols=["run_id", "ability"]).drop_duplicates("run_id")
            scores = scores[scores["run_id"].isin(df.loc[df["task"] == task, "run_id"])]
            scores["ability_band"] = pd.qcut(scores["ability"], 3, labels=["low", "middle", "high"]).astype(object)
            bands.append(scores.assign(task=task)[["task", "run_id", "ability_band"]])
    return df.merge(pd.concat(bands), on=["task", "run_id"], how="left").assign(weight=1.0)


class Errors:
    """Wrong-option counts as (n_items, 3) arrays on a fixed item index."""

    def __init__(self, wrong_options: pd.DataFrame):
        self.options = wrong_options.sort_values(KEYS).reset_index(drop=True)
        self.index = pd.MultiIndex.from_frame(self.options)
        self.items = self.options[["task", "item"]].iloc[::3].reset_index(drop=True)
        self.item_index = pd.MultiIndex.from_frame(self.items)

    def counts(self, df: pd.DataFrame) -> np.ndarray:
        n = df[df["wrong"]].groupby(KEYS)["weight"].sum()
        return n.reindex(self.index, fill_value=0).to_numpy(dtype=float).reshape(-1, 3)

    def error_rate(self, df: pd.DataFrame) -> np.ndarray:
        return df.groupby(["task", "item"])["wrong"].mean().reindex(self.item_index).to_numpy()


def shares(counts: np.ndarray) -> np.ndarray:
    return counts / counts.sum(axis=1, keepdims=True)


def top_credit(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per-item chance of naming the same top option, splitting ties."""
    ta, tb = a == a.max(axis=-1, keepdims=True), b == b.max(axis=-1, keepdims=True)
    return (ta & tb).sum(axis=-1) / (ta.sum(axis=-1) * tb.sum(axis=-1))


def share_r(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Correlation of shares; every item's shares average 1/3, so centre there."""
    a, b = a - 1 / 3, b - 1 / 3
    num = (a * b).sum(axis=(-1, -2))
    den = np.sqrt((a**2).sum(axis=(-1, -2)) * (b**2).sum(axis=(-1, -2)))
    return np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)


def compare(a: np.ndarray, b: np.ndarray, rng: np.random.Generator, n_boot: int) -> dict[str, float]:
    n = len(a)
    out: dict[str, float] = {"n_items": n, "errors_a": a.sum(), "errors_b": b.sum()}
    if n < 8:
        return out
    sa, sb = shares(a), shares(b)
    top, r = top_credit(sa, sb), float(share_r(sa, sb))
    idx = rng.integers(0, n, (n_boot, n))
    top_boot, r_boot = top[idx].mean(axis=1), share_r(sa[idx], sb[idx])
    perm = rng.random((n_boot, n, 3)).argsort(axis=-1)
    sb_perm = np.take_along_axis(np.broadcast_to(sb, (n_boot, n, 3)), perm, axis=-1)
    top_null = top_credit(np.broadcast_to(sa, sb_perm.shape), sb_perm).mean(axis=1)
    r_null = share_r(np.broadcast_to(sa, sb_perm.shape), sb_perm)
    out.update(
        top_agree=top.mean(),
        top_lo=np.quantile(top_boot, 0.025),
        top_hi=np.quantile(top_boot, 0.975),
        top_p=(1 + (top_null >= top.mean() - 1e-12).sum()) / (n_boot + 1),
        r=r,
        r_lo=np.nanquantile(r_boot, 0.025),
        r_hi=np.nanquantile(r_boot, 0.975),
        r_p=(1 + (r_null >= r - 1e-12).sum()) / (n_boot + 1),
    )
    return out


def split_half(
    children: pd.DataFrame, errors: Errors, eligible: np.ndarray, min_errors: int, n_split: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Agreement between random halves of the children, per task."""
    rows = []
    wrong = children[children["wrong"]]
    pos = pd.Series(np.arange(len(errors.index)), index=errors.index)
    for task in TASKS:
        w = wrong[wrong["task"] == task]
        cols = pos.reindex(pd.MultiIndex.from_frame(w[KEYS])).to_numpy()
        w, cols = w[~np.isnan(cols)], cols[~np.isnan(cols)].astype(int)
        users, user_codes = np.unique(w["user_id"].astype(str), return_inverse=True)
        mat = np.zeros((len(users), len(errors.index)))
        np.add.at(mat, (user_codes, cols), 1)
        ok_task = eligible & (errors.items["task"] == task).to_numpy()
        tops, rs, ns = [], [], []
        for _ in range(n_split):
            half = rng.permutation(len(users)) < len(users) // 2
            a, b = mat[half].sum(axis=0).reshape(-1, 3), mat[~half].sum(axis=0).reshape(-1, 3)
            keep = ok_task & (a.sum(axis=1) >= min_errors) & (b.sum(axis=1) >= min_errors)
            if keep.sum() < 8:
                continue
            sa, sb = shares(a[keep]), shares(b[keep])
            tops.append(top_credit(sa, sb).mean())
            rs.append(float(share_r(sa, sb)))
            ns.append(int(keep.sum()))
        if rs:
            r = float(np.mean(rs))
            reliability = 2 * r / (1 + r)
            rows.append(
                {
                    "task": task, "n_items": np.mean(ns), "n_children": len(users), "top_agree": np.mean(tops),
                    "r": r, "r_lo": np.quantile(rs, 0.025), "r_hi": np.quantile(rs, 0.975),
                    # Largest correlation a noise-free learner could reach with
                    # the full child sample (Spearman-Brown, then square root).
                    "r_ceiling": np.sqrt(max(reliability, 0.0)),
                }
            )
    return pd.DataFrame(rows)


def main() -> int:
    args = parse_args()
    root = args.project_root
    rng = np.random.default_rng(args.seed)
    models, wrong_options = load_models(root / "results" / args.version)
    children = load_children(root / "data" / "responses" / args.version)
    child_items = pd.MultiIndex.from_frame(children[["task", "item"]].drop_duplicates())
    wrong_options = wrong_options[
        pd.MultiIndex.from_frame(wrong_options[["task", "item"]]).isin(child_items)
    ]
    errors = Errors(wrong_options)
    out_dir = root / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Coverage: of errors on comparable items, how many hit a listed wrong option?
    coverage = []
    for who, df in (("children", children), ("models", models[models["language"] == "en"])):
        for task, g in df.groupby("task"):
            on_items = pd.MultiIndex.from_frame(g[["task", "item"]]).isin(errors.item_index)
            w = g[on_items & g["wrong"]]
            matched = pd.MultiIndex.from_frame(w[KEYS]).isin(errors.index)
            coverage.append(
                {
                    "who": who, "task": task, "trials": len(g), "on_comparable_items": on_items.mean(),
                    "comparable_items": g.loc[on_items, "item"].nunique(), "errors": len(w),
                    "errors_matched": matched.mean() if len(w) else np.nan,
                    "parsed": g.loc[on_items, "parsed"].mean() if "parsed" in g else 1.0,
                }
            )
    coverage = pd.DataFrame(coverage)
    coverage.to_csv(out_dir / "shared_errors_coverage.csv", index=False)
    print(coverage.round(3).to_string(index=False))

    en = models[models["language"] == "en"]
    small, large = en[en["size"] <= 2.5], en[en["size"] > 15]
    middle = en[(en["size"] > 2.5) & (en["size"] <= 15)]
    model_groups = {"models:en": en, "models:<=2.5B": small, "models:3-15B": middle, "models:>15B+API": large}
    for lang in ("de", "es"):
        model_groups[f"models:{lang}"] = models[models["language"] == lang]
    # English runs of only the models that also have translated runs.
    translated = {re.sub(r"-(de|es)$", "", m) for m in models.loc[models["language"] != "en", "model"]}
    model_groups["models:en-matched"] = en[en["model"].isin(translated)]
    single = {f"model:{m}": g for m, g in en.groupby("model")}
    child_groups = {"children:all": children}
    for col, prefix in (("site", "site"), ("age_band", "age"), ("ability_band", "ability")):
        child_groups.update({f"children:{prefix}={v}": g for v, g in children.groupby(col)})

    counts = {name: errors.counts(df) for name, df in {**model_groups, **child_groups}.items()}
    # Unweighted, so the threshold counts real errors.
    counts.update({name: errors.counts(df.assign(weight=1.0)) for name, df in single.items()})
    accuracy = en.assign(c=en["option"] == en["answer"]).groupby(["model", "task"])["c"].mean()
    child_error = errors.error_rate(children)
    long = pd.concat(
        [errors.options.assign(group=name, errors=c.ravel().round(3)) for name, c in counts.items()]
    )
    groups = children.drop_duplicates(["task", "item"])[["task", "item", "item_group"]]
    long = long.merge(groups, on=["task", "item"], how="left")
    long["child_error_rate"] = np.tile(np.repeat(child_error, 3), len(counts))
    long.to_csv(out_dir / "shared_errors_counts.csv", index=False)

    pairs: list[tuple[str, str, str]] = [("main", m, "children:all") for m in model_groups]
    sub = [c for c in child_groups if c != "children:all"]
    pairs += [("by_child_group", m, c) for m in model_groups for c in sub]
    pairs += [
        ("child_vs_child", a, b)
        for i, a in enumerate(sub) for b in sub[i + 1:] if a.split("=")[0] == b.split("=")[0]
    ]
    tasks = errors.items["task"].to_numpy()
    rows = []

    def add(kind: str, a: str, b: str, min_rate: float, min_errors: int) -> None:
        ca, cb = counts[a], counts[b]
        ok = (child_error >= min_rate) & (ca.sum(axis=1) >= min_errors) & (cb.sum(axis=1) >= min_errors)
        for task in TASKS:
            keep = ok & (tasks == task)
            rows.append(
                {"kind": kind, "task": task, "a": a, "b": b, "min_child_error": min_rate,
                 "min_errors": min_errors, "accuracy": accuracy.get((a.removeprefix("model:"), task), np.nan),
                 **compare(ca[keep], cb[keep], rng, args.n_boot)}
            )

    for kind, a, b in pairs:
        add(kind, a, b, args.min_child_error, args.min_errors)
    for name in single:
        add("single_model", name, "children:all", args.min_child_error, args.min_errors_single)
        for min_errors in (1, 5):
            add("single_model_sensitivity", name, "children:all", args.min_child_error, min_errors)
    for min_rate in (0.05, 0.10, 0.20):
        for min_errors in (5, 10, 20, 40):
            add("sensitivity", "models:en", "children:all", min_rate, min_errors)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out_dir / "shared_errors_metrics.csv", index=False)

    halves = split_half(
        children, errors, child_error >= args.min_child_error, args.min_errors, args.n_split, rng
    )
    halves.to_csv(out_dir / "shared_errors_splithalf.csv", index=False)
    print(f"\nWrote counts ({len(long)} rows), metrics ({len(metrics)} rows) and split halves to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
