#!/usr/bin/env python3
"""Score each model as a respondent on the children's IRT scale.

For every (model, task) this places the model on the same latent ability scale
as the LEVANTE children, using the children's fitted item parameters:

    P(correct | theta) = g + (1 - g) * logistic(a * theta + d)

It then asks whether the children's item parameters describe the model's
response pattern at all (person fit), and only reports an age equivalent when
they do and the model's ability falls inside the range children cover.

Method
- Responses are the per-item mean of ``is_correct`` across all runs of a model.
- ``theta`` is the maximum-likelihood estimate on a fixed grid; ``theta_se`` is
  from the test information of a single administration of the matched items.
  A ``theta`` at the grid edge (-8 or 8) means the model is at floor (chance or
  below) or at ceiling on the matched items, not a measured ability.
- Person fit is a parametric bootstrap: response patterns are simulated from
  the IRT model at ``theta``, each is re-scored, and the model's log-likelihood
  is compared with the simulated patterns that score at about the same ability.
  ``fit_z`` well below zero means the model misses items children of that
  ability get right (and/or the reverse).
- The age equivalent maps ``theta`` onto the children's mean ability by age
  (isotonic in age) for children tested in the model's prompt language, falling
  back to all children when that group is too small.
- The item table reports differential item functioning for English runs:
  negative ``dif_z`` means the item is harder for models than for children of
  equal ability. Models are not independent, so treat it as descriptive.

Tasks whose result item ids cannot be matched to IRT item ids are skipped.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from estimate_model_age_equivalency_accuracy import (  # noqa: E402
    parse_language,
    weighted_isotonic_increasing,
)
from plot_human_ability_by_age_lines import load_child_ability  # noqa: E402

THETA_GRID = np.round(np.arange(-8.0, 8.0001, 0.05), 2)
MISFIT_P = 0.05
FIT_THETA_TOLERANCE = 0.25


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--version", default="v1", help="Data/results version.")
    parser.add_argument("--project-root", type=Path, default=Path("."), help="Project root path.")
    parser.add_argument(
        "--output-csv",
        default="results/comparison/model_irt_ability.csv",
        help="Output CSV: one row per (task, model).",
    )
    parser.add_argument(
        "--output-item-csv",
        default="results/comparison/model_irt_item_dif.csv",
        help="Output CSV: one row per (task, item) with model-vs-child DIF.",
    )
    parser.add_argument("--min-items", type=int, default=10, help="Minimum matched items to score a task.")
    parser.add_argument("--min-children", type=int, default=5, help="Minimum children per age bin.")
    parser.add_argument("--n-sim", type=int, default=1000, help="Bootstrap samples for person fit.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for person fit.")
    return parser.parse_args()


def canonical_uid(uid: str) -> str:
    """Normalize known naming differences between result and IRT item ids."""
    uid = re.sub(r"^vocab_(word)?_", "vocab_", str(uid).strip())
    return re.sub(r"^tom_story\d+_", "tom_", uid)


def load_item_params(irt_dir: Path) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for path in sorted(irt_dir.glob("*_item_params.csv")):
        params = pd.read_csv(path)
        missing = {"item_uid", "difficulty", "discrimination", "guessing"} - set(params.columns)
        if missing:
            raise RuntimeError(
                f"{path} lacks {sorted(missing)}; re-run scripts/data_prep/download_levante_data.R"
            )
        params["irt_item_uid"] = params["item_uid"]
        params["item_uid"] = params["item_uid"].map(canonical_uid)
        out[path.name.removesuffix("_item_params.csv")] = params.drop_duplicates(
            "item_uid", keep=False
        ).set_index("item_uid")
    return out


def load_model_item_means(version_dir: Path, tasks: list[str]) -> pd.DataFrame:
    """Per (model, task, item) mean correctness across all runs of the model."""
    frames: list[pd.DataFrame] = []
    for model_dir in sorted(p for p in version_dir.iterdir() if p.is_dir()):
        for task in tasks:
            for run, path in enumerate(sorted(model_dir.rglob(f"{task}.csv"))):
                if "cache" in path.parts:
                    continue
                df = pd.read_csv(path, usecols=["item_uid", "is_correct"])
                frames.append(df.assign(model=model_dir.name, task=task, run=run))
    if not frames:
        raise RuntimeError(f"No per-task result CSVs found under {version_dir}")
    trials = pd.concat(frames, ignore_index=True)
    trials["item_uid"] = trials["item_uid"].map(canonical_uid)
    trials["is_correct"] = trials["is_correct"].astype(float)
    return trials.groupby(["model", "task", "item_uid"], as_index=False).agg(
        p_correct=("is_correct", "mean"), n_runs=("run", "nunique")
    )


def item_probs(params: pd.DataFrame, theta: np.ndarray) -> np.ndarray:
    """P(correct) with shape (len(theta), n_items)."""
    a = params["discrimination"].to_numpy()
    d = params["difficulty"].to_numpy()
    g = params["guessing"].to_numpy()
    p = g + (1.0 - g) / (1.0 + np.exp(-(np.outer(theta, a) + d)))
    return np.clip(p, 1e-9, 1.0 - 1e-9)


def score_respondent(
    k: np.ndarray, params: pd.DataFrame, rng: np.random.Generator, n_sim: int
) -> dict[str, float]:
    """ML ability, its standard error, and bootstrap person fit for one respondent."""
    p_grid = item_probs(params, THETA_GRID)
    log_p, log_q = np.log(p_grid), np.log1p(-p_grid)
    loglik = log_p @ k + log_q @ (1.0 - k)
    best = int(np.argmax(loglik))
    p = p_grid[best]

    a = params["discrimination"].to_numpy()
    g = params["guessing"].to_numpy()
    info = float(np.sum(a**2 * (p - g) ** 2 * (1.0 - p) / ((1.0 - g) ** 2 * p)))

    sims = (rng.random((n_sim, k.size)) < p).astype(float)
    sim_grid = sims @ log_p.T + (1.0 - sims) @ log_q.T
    # Compare only with simulated patterns that score at (nearly) the same
    # ability; without this the test flags far fewer than MISFIT_P by chance.
    near = np.abs(THETA_GRID[sim_grid.argmax(axis=1)] - THETA_GRID[best]) <= FIT_THETA_TOLERANCE
    sim_loglik = sim_grid.max(axis=1)[near if near.sum() >= 30 else slice(None)]
    sd = float(sim_loglik.std())
    return {
        "theta": float(THETA_GRID[best]),
        "theta_se": 1.0 / np.sqrt(info) if info > 0 else float("nan"),
        "fit_z": (float(loglik[best]) - float(sim_loglik.mean())) / sd if sd > 0 else float("nan"),
        "fit_p": float(np.mean(sim_loglik <= loglik[best] + 1e-9)),
    }


def child_age_curves(children: pd.DataFrame, min_children: int) -> dict[tuple[str, str], pd.DataFrame]:
    """Isotonic mean ability by age bin, keyed by (task, language) with language 'all' pooled."""
    curves: dict[tuple[str, str], pd.DataFrame] = {}
    pooled = children.assign(language="all")
    for (task, lang), grp in pd.concat([children, pooled]).groupby(["task_id", "language"]):
        bins = grp.groupby("age_bin").agg(
            age=("age", "mean"), ability=("ability", "mean"), n=("ability", "size")
        )
        bins = bins[bins["n"] >= min_children].sort_values("age")
        if len(bins) < 2:
            continue
        bins["ability"] = weighted_isotonic_increasing(
            bins["ability"].to_numpy(dtype=float), bins["n"].to_numpy(dtype=float)
        )
        curves[(str(task), str(lang))] = bins.groupby("ability", as_index=False)["age"].mean()
    return curves


def age_equivalent(theta: float, fit_ok: bool, curve: pd.DataFrame | None) -> tuple[float | None, str]:
    if curve is None:
        return None, "no_child_curve"
    if not fit_ok:
        return None, "misfit"
    ability = curve["ability"].to_numpy()
    if theta < ability[0]:
        return None, "below_youngest_bin"
    if theta > ability[-1]:
        return None, "above_oldest_bin"
    return float(np.interp(theta, ability, curve["age"].to_numpy())), "in_range"


def main() -> int:
    args = parse_args()
    root = args.project_root
    item_params = load_item_params(root / "data" / "responses" / args.version / "irt_models")
    means = load_model_item_means(root / "results" / args.version, sorted(item_params))
    children = load_child_ability(root, args.version, min_age=5.0, max_age=14.75, bin_width=1.0)
    curves = child_age_curves(children, args.min_children)
    rng = np.random.default_rng(args.seed)

    rows: list[dict] = []
    item_frames: list[pd.DataFrame] = []
    for task, task_means in means.groupby("task"):
        params_all = item_params[task]
        n_result_items = task_means["item_uid"].nunique()
        task_means = task_means[task_means["item_uid"].isin(params_all.index)]
        n_matched = task_means["item_uid"].nunique()
        print(f"{task}: {n_matched} of {n_result_items} result items matched to {len(params_all)} IRT items")
        if n_matched < args.min_items:
            print(f"  skipping {task}: fewer than {args.min_items} matched items")
            continue

        for model, grp in task_means.groupby("model"):
            if len(grp) < args.min_items:
                continue
            params = params_all.loc[grp["item_uid"]]
            k = grp["p_correct"].to_numpy()
            fit = score_respondent(k, params, rng, args.n_sim)
            fit_ok = fit["fit_p"] >= MISFIT_P
            language = parse_language(model)
            reference = language if (task, language) in curves else "all"
            age, status = age_equivalent(fit["theta"], fit_ok, curves.get((task, reference)))
            rows.append(
                {
                    "task": task,
                    "model": model,
                    "language": language,
                    "n_items": len(grp),
                    "n_runs": int(grp["n_runs"].max()),
                    "accuracy": float(k.mean()),
                    **fit,
                    "fit_ok": fit_ok,
                    "age_reference": reference,
                    "age_equivalent": age,
                    "age_status": status,
                }
            )
            if language == "en":
                expected = item_probs(params, np.array([fit["theta"]]))[0]
                item_frames.append(
                    pd.DataFrame(
                        {
                            "task": task,
                            "item_uid": params["irt_item_uid"].to_numpy(),
                            "difficulty": params["difficulty"].to_numpy(),
                            "observed": k,
                            "expected": expected,
                            "variance": expected * (1.0 - expected),
                        }
                    )
                )

    if not rows:
        raise RuntimeError("No (task, model) pairs could be scored.")
    out = pd.DataFrame(rows).sort_values(["task", "model"], kind="stable")
    output_csv = root / args.output_csv
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_csv, index=False)
    print(f"Wrote {output_csv} ({len(out)} rows)")

    if item_frames:
        items = (
            pd.concat(item_frames, ignore_index=True)
            .groupby(["task", "item_uid"], as_index=False)
            .agg(
                difficulty=("difficulty", "first"),
                n_models=("observed", "size"),
                model_accuracy=("observed", "mean"),
                expected_accuracy=("expected", "mean"),
                residual=("observed", "sum"),
                expected_sum=("expected", "sum"),
                variance=("variance", "sum"),
            )
        )
        items["dif_z"] = (items["residual"] - items["expected_sum"]) / np.sqrt(items["variance"])
        items = items.drop(columns=["residual", "expected_sum", "variance"])
        output_item_csv = root / args.output_item_csv
        items.to_csv(output_item_csv, index=False)
        print(f"Wrote {output_item_csv} ({len(items)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
