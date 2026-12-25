#!/usr/bin/env python3
"""Test what draws models and children to particular wrong answers.

From repo root: python scripts/analysis/shared_errors_explain.py
(run scripts/analysis/shared_errors.py first)

Each wrong option gets simple features. For each feature and group:

- ``lift``: share of errors landing on options with the feature, divided by the
  share expected if wrong options were picked at random. Only items where some
  but not all wrong options have the feature count. 1 means no pull.

For each task, ``r_raw`` is the model-child correlation of wrong-option shares
and ``r_residual`` the same after regressing both on the task's features, so it
is the agreement those features do not explain.

Outputs (results/analysis/):
- shared_errors_features.csv   one row per wrong option with its features
- shared_errors_lift.csv       feature lifts per group with item-bootstrap CIs
- shared_errors_residual.csv   raw and residual agreement per task
- shared_errors_age.csv        agreement with models by child age, same items
"""

from __future__ import annotations

import argparse
import re
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from shared_errors import AGE_LABELS, KEYS, load_models, share_r  # noqa: E402

LIFT_GROUPS = ["children:all", "models:en", "models:<=2.5B", "models:3-15B", "models:>15B+API"]
FEATURES = {
    "egma-math": ["closest", "off_by_one", "same_units_digit", "too_large", "repeats_operand", "wrong_operation"],
    "matrix-reasoning": ["foil_t2", "foil_t3", "foil_t4"],
    "trog": ["same_words", "most_word_overlap"],
    "vocab": ["most_similar_clip", "most_similar_minilm"],
}
# Continuous versions used as regressors in place of the yes/no features.
REGRESSORS = {
    "egma-math": FEATURES["egma-math"],
    "matrix-reasoning": ["foil_t2", "foil_t3"],
    "trog": ["same_words", "word_overlap"],
    "vocab": ["sim_clip", "sim_minilm"],
}


def number(text: str) -> float | None:
    try:
        return float(Fraction(text.replace(" ", "")))
    except (ValueError, ZeroDivisionError):
        return None


def math_features(item: str, answer: str, option: str) -> dict[str, object]:
    a, o = number(answer), number(option)
    m = re.match(r"math_(add|subtract|multiply)_(\d+)_(\d+)$", item)
    if a is None or o is None or m is None:
        return {}
    x, y = int(m.group(2)), int(m.group(3))
    others = {"add": {abs(x - y)}, "subtract": {x + y}, "multiply": {x + y, abs(x - y)}}[m.group(1)]
    return {
        "distance": abs(o - a),
        "off_by_one": abs(o - a) == 1,
        "same_units_digit": o != a and (o - a) % 10 == 0,
        "too_large": o > a,
        "repeats_operand": o in (x, y),
        "wrong_operation": o in others,
    }


def words(option: str) -> list[str]:
    return sorted(w for w in re.split(r"[-_ ]+", option) if w and not w.isdigit())


def trog_features(answer: str, option: str) -> dict[str, object]:
    a, o = words(answer), words(option)
    union = set(a) | set(o)
    return {"same_words": a == o, "word_overlap": len(set(a) & set(o)) / max(len(union), 1)}


def text_similarity(pairs: pd.DataFrame) -> pd.DataFrame:
    """Cosine similarity of answer and option under CLIP and MiniLM text encoders."""
    import torch
    from transformers import AutoModel, AutoTokenizer, CLIPModel, CLIPTokenizerFast

    texts = sorted(set(pairs["answer"]) | set(pairs["option"]))
    prompts = [f"a clear photo of {t}" for t in texts]
    out = pairs.copy()
    with torch.no_grad():
        name = "openai/clip-vit-base-patch32"
        batch = CLIPTokenizerFast.from_pretrained(name)(prompts, padding=True, return_tensors="pt")
        model = CLIPModel.from_pretrained(name)
        clip = model.text_projection(model.text_model(**batch).pooler_output)
        name = "sentence-transformers/all-MiniLM-L6-v2"
        batch = AutoTokenizer.from_pretrained(name)(texts, padding=True, return_tensors="pt")
        hidden = AutoModel.from_pretrained(name)(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1)
        minilm = (hidden * mask).sum(1) / mask.sum(1)
    for col, emb in (("sim_clip", clip), ("sim_minilm", minilm)):
        emb = torch.nn.functional.normalize(emb.float(), dim=-1).numpy()
        vec = dict(zip(texts, emb))
        out[col] = [float(vec[a] @ vec[o]) for a, o in zip(pairs["answer"], pairs["option"])]
    return out


def build_features(options: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in options.itertuples(index=False):
        feats: dict[str, object] = {}
        if r.task == "egma-math":
            feats = math_features(r.item, r.answer, r.option)
        elif r.task == "trog":
            feats = trog_features(r.answer, r.option)
        elif r.task == "matrix-reasoning":
            kind = re.search(r"_t(\d)_", r.option)
            feats = {f"foil_t{k}": bool(kind) and kind.group(1) == str(k) for k in (2, 3, 4)}
        rows.append(feats)
    df = pd.concat([options.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    vocab = df["task"] == "vocab"
    sims = text_similarity(df.loc[vocab, ["answer", "option"]])
    df.loc[vocab, ["sim_clip", "sim_minilm"]] = sims[["sim_clip", "sim_minilm"]].to_numpy()
    by_item = df.groupby(["task", "item"])
    for col, source, sign in (
        ("closest", "distance", -1), ("most_word_overlap", "word_overlap", 1),
        ("most_similar_clip", "sim_clip", 1), ("most_similar_minilm", "sim_minilm", 1),
    ):
        score = sign * pd.to_numeric(df[source])
        best = score == score.groupby([df["task"], df["item"]]).transform("max")
        df[col] = best.where(by_item[source].transform("count") == 3)
    return df


def boot_ci(num: np.ndarray, den: np.ndarray, rng: np.random.Generator, n: int) -> tuple[float, float]:
    idx = rng.integers(0, len(num), (n, len(num)))
    return tuple(np.quantile(num[idx].sum(axis=1) / den[idx].sum(axis=1), [0.025, 0.975]))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--version", default="v1")
    p.add_argument("--project-root", type=Path, default=Path("."))
    p.add_argument("--min-child-error", type=float, default=0.10)
    p.add_argument("--min-errors", type=int, default=10)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    out_dir = args.project_root / "results" / "analysis"
    rng = np.random.default_rng(args.seed)

    counts = pd.read_csv(out_dir / "shared_errors_counts.csv", dtype={"option": str})
    wide = counts.pivot_table(index=[*KEYS, "child_error_rate"], columns="group", values="errors").reset_index()
    models, _ = load_models(args.project_root / "results" / args.version)
    answers = models.groupby(["task", "item"])["answer"].agg(lambda s: s.mode().iat[0]).reset_index()
    df = build_features(wide.merge(answers, on=["task", "item"], how="left"))
    feature_cols = sorted({f for fs in (*FEATURES.values(), *REGRESSORS.values()) for f in fs})
    df[[*KEYS, "answer", *feature_cols]].to_csv(out_dir / "shared_errors_features.csv", index=False)

    df = df[(df["child_error_rate"] >= args.min_child_error) & df["task"].isin(FEATURES)]
    df = df.sort_values(KEYS).reset_index(drop=True)
    group_cols = [c for c in wide.columns if c.startswith(("children:", "models:"))]
    totals = df.groupby(["task", "item"])[group_cols].transform("sum")
    share = df[group_cols] / totals.where(totals > 0)

    lifts, residuals, ages = [], [], []
    for task, feats in FEATURES.items():
        rows = df["task"] == task
        for feat in feats:
            f = pd.to_numeric(df.loc[rows, feat].astype(float)).to_numpy().reshape(-1, 3)
            useful = ~np.isnan(f).any(axis=1) & (f.sum(axis=1) > 0) & (f.sum(axis=1) < 3)
            for group in LIFT_GROUPS:
                s = share.loc[rows, group].to_numpy().reshape(-1, 3)
                ok = useful & (totals.loc[rows, group].to_numpy()[::3] >= args.min_errors)
                if ok.sum() < 8:
                    continue
                num, den = (s[ok] * f[ok]).sum(axis=1), f[ok].mean(axis=1)
                lo, hi = boot_ci(num, den, rng, args.n_boot)
                lifts.append({"task": task, "feature": feat, "group": group, "n_items": int(ok.sum()),
                              "lift": num.sum() / den.sum(), "lo": lo, "hi": hi})

        x = df.loc[rows, REGRESSORS[task]].astype(float).to_numpy().reshape(-1, 3, len(REGRESSORS[task]))
        x = x - x.mean(axis=1, keepdims=True)
        kids = share.loc[rows, "children:all"].to_numpy().reshape(-1, 3)
        kid_n = totals.loc[rows, "children:all"].to_numpy()[::3]
        for group in LIFT_GROUPS[1:]:
            s = share.loc[rows, group].to_numpy().reshape(-1, 3)
            ok = (kid_n >= args.min_errors) & (totals.loc[rows, group].to_numpy()[::3] >= args.min_errors)
            ok &= ~np.isnan(x).any(axis=(1, 2))
            n = int(ok.sum())
            if n < 8:
                continue

            def agreement(i: np.ndarray) -> tuple[float, float, float, float]:
                a, b, xi = s[ok][i] - 1 / 3, kids[ok][i] - 1 / 3, x[ok][i].reshape(-1, x.shape[2])
                fit = [xi @ np.linalg.lstsq(xi, y.ravel(), rcond=None)[0] for y in (a, b)]
                ra, rb = a.ravel() - fit[0], b.ravel() - fit[1]
                r2 = [1 - (res @ res) / (y.ravel() @ y.ravel()) for res, y in ((ra, a), (rb, b))]
                raw = float(share_r(s[ok][i], kids[ok][i]))
                return raw, float(ra @ rb / np.sqrt((ra @ ra) * (rb @ rb))), r2[0], r2[1]

            est = agreement(np.arange(n))
            boot = np.array([agreement(rng.integers(0, n, n))[:2] for _ in range(args.n_boot)])
            q = np.quantile(boot, [0.025, 0.975], axis=0)
            residuals.append({"task": task, "group": group, "n_items": n, "r_raw": est[0], "raw_lo": q[0, 0],
                              "raw_hi": q[1, 0], "r_residual": est[1], "res_lo": q[0, 1], "res_hi": q[1, 1],
                              "r2_models": est[2], "r2_children": est[3]})

        bands = [f"children:age={b}" for b in AGE_LABELS]
        band_n = totals.loc[rows, bands].to_numpy()[::3]
        for group in LIFT_GROUPS[1:]:
            s = share.loc[rows, group].to_numpy().reshape(-1, 3)
            ok = (band_n >= 5).all(axis=1) & (totals.loc[rows, group].to_numpy()[::3] >= args.min_errors)
            n = int(ok.sum())
            if n < 8:
                continue
            k = [share.loc[rows, b].to_numpy().reshape(-1, 3)[ok] for b in bands]
            idx = rng.integers(0, n, (args.n_boot, n))
            boot = np.array([share_r(s[ok][idx], b[idx]) for b in k])
            trend = boot[-1] - boot[0]
            ages.append({"task": task, "group": group, "n_items": n,
                         **{f"r_{a}": float(share_r(s[ok], b)) for a, b in zip(AGE_LABELS, k)},
                         "oldest_minus_youngest": float(share_r(s[ok], k[-1]) - share_r(s[ok], k[0])),
                         "diff_lo": np.quantile(trend, 0.025), "diff_hi": np.quantile(trend, 0.975)})

    for name, rows in (("lift", lifts), ("residual", residuals), ("age", ages)):
        table = pd.DataFrame(rows)
        table.to_csv(out_dir / f"shared_errors_{name}.csv", index=False)
        print(f"\n== {name}\n{table.round(2).to_string(index=False)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
