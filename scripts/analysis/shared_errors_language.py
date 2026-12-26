#!/usr/bin/env python3
"""Test whether models share more errors with children who speak their prompt language.

From repo root: python scripts/analysis/shared_errors_language.py

Uses only models with English, German and Spanish runs. ``gain`` is the
model-child correlation of wrong-option shares when prompt language and site
match, minus the same when they do not, averaged over the three sites. With the
same items at every site, an overall advantage of one language or one site
cancels out.

- ``p``: one-sided, from shuffling the three language labels within each model.
- ``p_family``: the same, but all sizes of a model family are shuffled together.
- ``lo``/``hi``: 95% interval from resampling items.

``items = common`` uses items with enough errors at all three sites (the main
test); ``per site`` uses each site's own items, which are more but differ.

Outputs (results/analysis/):
- shared_errors_language.csv     one row per task and item set
- shared_errors_language_r.csv   the correlations, per prompt language and site
- shared_errors_language_accuracy.csv   accuracy of the same models by prompt
  language, on items each model has in all three, with the difference from
  English (95% interval from resampling models). Unreadable answers are wrong.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from shared_errors import Errors, load_children, load_models, share_r  # noqa: E402

# Prompt language and the site where children speak it, in matching order.
LANGUAGES = ["en", "de", "es"]
SITES = ["Canada", "Germany", "Colombia"]
TASKS = ["trog", "vocab", "egma-math"]


def error_shares(counts: np.ndarray) -> np.ndarray:
    """Shares of each item's errors; items without errors carry no information."""
    total = counts.sum(axis=-1, keepdims=True)
    return np.divide(counts, total, out=np.full_like(counts, 1 / 3), where=total > 0)


def r_table(models: np.ndarray, children: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Correlations (..., language, site) from (..., language, item, 3) counts."""
    a, b = error_shares(models), error_shares(children)
    return np.stack([share_r(a[..., k, :], np.broadcast_to(b[s][k], a[..., k, :].shape))
                     for s, k in enumerate(keep)], axis=-1)


def gain(r: np.ndarray) -> np.ndarray:
    same = np.trace(r, axis1=-2, axis2=-1)
    return same / 3 - (r.sum(axis=(-1, -2)) - same) / 6


def shuffled_p(
    counts: np.ndarray, children: np.ndarray, keep: np.ndarray, groups: np.ndarray, observed: float,
    n_perm: int, rng: np.random.Generator,
) -> float:
    hits = done = 0
    while done < n_perm:
        n = min(500, n_perm - done)
        order = rng.random((n, groups.max() + 1, 3)).argsort(axis=-1)[:, groups]
        pooled = np.einsum("dmsl,mlio->dsio", np.eye(3)[order], counts, optimize=True)
        hits += int((gain(r_table(pooled, children, keep)) >= observed - 1e-12).sum())
        done += n
    return (1 + hits) / (n_perm + 1)


def accuracy_by_language(models: pd.DataFrame, n_boot: int, rng: np.random.Generator) -> pd.DataFrame:
    models = models.assign(right=models["option"] == models["answer"])
    items = models.groupby(["task", "base", "item", "language"])["right"].mean().unstack().dropna()
    readable = models.groupby(["task", "language"])["parsed"].mean()
    rows = []
    for task, acc in items.groupby(["task", "base"]).mean().groupby("task"):
        for lang in LANGUAGES:
            diff = (acc[lang] - acc["en"]).to_numpy()
            boot = diff[rng.integers(0, len(diff), (n_boot, len(diff)))].mean(axis=1)
            rows.append({
                "task": task, "language": lang, "n_models": len(acc),
                "n_items": items.loc[task].index.get_level_values("item").nunique(),
                "accuracy": acc[lang].mean(), "readable": readable[task, lang], "minus_en": diff.mean(),
                "lo": np.quantile(boot, 0.025), "hi": np.quantile(boot, 0.975),
                "models_better": int((diff > 0).sum()),
            })
    return pd.DataFrame(rows)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--version", default="v1")
    p.add_argument("--project-root", type=Path, default=Path("."))
    p.add_argument("--output-dir", default="results/analysis")
    p.add_argument("--min-child-error", type=float, default=0.10)
    p.add_argument("--min-errors", type=int, default=10)
    p.add_argument("--n-perm", type=int, default=10000)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    rng = np.random.default_rng(args.seed)

    models, wrong_options = load_models(args.project_root / "results" / args.version)
    children = load_children(args.project_root / "data" / "responses" / args.version)
    errors = Errors(wrong_options)
    models["base"] = models["model"].str.replace(r"-(de|es)$", "", regex=True)
    n_languages = models.groupby("base")["language"].nunique()
    bases = sorted(n_languages[n_languages == 3].index)
    families = pd.factorize(np.array([re.split(r"[-_]", b)[0] for b in bases]))[0]
    print(f"{len(bases)} models in {families.max() + 1} families: {', '.join(bases)}")

    counts = np.stack([
        [errors.counts(models[(models["base"] == b) & (models["language"] == lang)]) for lang in LANGUAGES]
        for b in bases
    ])
    child_counts = np.stack([errors.counts(children[children["site"] == s]) for s in SITES])
    tasks = errors.items["task"].to_numpy()
    enough_children = child_counts.sum(axis=-1) >= args.min_errors
    # Pooled over languages, so shuffling labels cannot change which items count.
    eligible = (errors.error_rate(children) >= args.min_child_error) & (
        counts.sum(axis=(0, 1, 3)) >= 3 * args.min_errors
    )

    rows, tables = [], []
    for task in TASKS:
        per_site = enough_children & eligible & (tasks == task)
        for name, keep in (("common", np.tile(per_site.all(axis=0), (3, 1))), ("per site", per_site)):
            pooled = counts.sum(axis=0)
            r = r_table(pooled, child_counts, keep)
            observed = float(gain(r))
            used = np.flatnonzero(keep.any(axis=0))
            boot = []
            for _ in range(args.n_boot):
                idx = rng.choice(used, len(used))
                boot.append(float(gain(r_table(pooled[:, idx], child_counts[:, idx], keep[:, idx]))))
            rows.append({
                "task": task, "items": name, "n_items": "/".join(str(k.sum()) for k in keep),
                "n_models": len(bases), "gain": observed,
                "lo": np.quantile(boot, 0.025), "hi": np.quantile(boot, 0.975),
                "p": shuffled_p(counts, child_counts, keep, np.arange(len(bases)), observed, args.n_perm, rng),
                "p_family": shuffled_p(counts, child_counts, keep, families, observed, args.n_perm, rng),
            })
            tables += [
                {"task": task, "items": name, "language": lang, "site": site, "r": r[i, j]}
                for i, lang in enumerate(LANGUAGES) for j, site in enumerate(SITES)
            ]
    out_dir = args.project_root / args.output_dir
    result, table = pd.DataFrame(rows), pd.DataFrame(tables)
    result.to_csv(out_dir / "shared_errors_language.csv", index=False)
    table.to_csv(out_dir / "shared_errors_language_r.csv", index=False)
    accuracy = accuracy_by_language(models[models["base"].isin(bases)], args.n_boot, rng)
    accuracy.to_csv(out_dir / "shared_errors_language_accuracy.csv", index=False)
    print(accuracy.round(3).to_string(index=False))
    print(result.round(4).to_string(index=False))
    print(table.pivot_table(index=["task", "items", "language"], columns="site", values="r").round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
