#!/usr/bin/env python3
"""Do shared errors come from the words or the pictures?

Removing the images from sentence understanding and vocabulary would leave no
answer options, and naming them would give the answer away. So the correct
option is dropped and the model picks the best of the three wrong ones, once
from the pictures and once from their short text labels. Every item is asked in
all six option orders, which cancels any preference for a letter.

Run from the repo root:
  python scripts/analysis/shared_errors_forced.py run --model internvl35 --size 4B
  python scripts/analysis/shared_errors_forced.py compare

`run` needs a GPU and data/assets, and writes
results/analysis/shared_errors_forced_<model>-<size>.csv. `compare` needs those
files plus shared_errors_counts.csv from shared_errors.py.
"""

from __future__ import annotations

import argparse
import re
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "results" / "analysis"
TASKS = ["trog", "vocab"]
CONDITIONS = ["pictures", "labels"]
LETTERS = ["A", "B", "C"]
PROMPT = 'Choose the {kind} that best matches the text: "{phrase}". Answer with A, B, or C.\n{options}'


def label_text(option: str) -> str:
    """'78-white-cow-chase-black-cat' -> 'white cow chase black cat'."""
    return re.sub(r"\d+$", "", re.sub(r"^\d+-", "", option)).replace("-", " ").strip()


def build_trials(task: str, version: str, max_items: int | None) -> list[dict]:
    from levante_bench.config import get_task_def
    from levante_bench.tasks import get_task_dataset

    data_root = REPO_ROOT / "data"
    dataset = get_task_dataset(task)(
        task_def=get_task_def(task, version, data_root=data_root), version=version, data_root=data_root
    )
    trials, seen = [], set()
    for i in range(len(dataset)):
        t = dataset[i]
        answer = t["option_labels"].index(t["correct_label"])
        wrong = [(o, p) for j, (o, p) in enumerate(zip(t["options"], t["option_image_paths"])) if j != answer]
        # Two wrong options with the same label cannot be told apart in text.
        if (
            t["item_uid"] in seen or t["context_image_paths"] or len(wrong) != 3
            or len({label_text(o) for o, _ in wrong}) != 3
        ):
            continue
        seen.add(t["item_uid"])
        phrase = str(dataset.manifest.iloc[i]["prompt_phrase"])
        for condition in CONDITIONS:
            for order, perm in enumerate(permutations(wrong)):
                shown = [f"<image{k + 1}>" if condition == "pictures" else label_text(o) for k, (o, _) in enumerate(perm)]
                trials.append({
                    "trial_id": f"{t['item_uid']}|{condition}|{order}",
                    "item_uid": t["item_uid"],
                    "prompt": PROMPT.format(
                        kind="image" if condition == "pictures" else "description",
                        phrase=phrase,
                        options="; ".join(f"{a}: {s}" for a, s in zip(LETTERS, shown)),
                    ),
                    "options": [o for o, _ in perm],
                    "option_labels": LETTERS,
                    "correct_label": "",
                    "context_image_paths": [],
                    "option_image_paths": [p for _, p in perm] if condition == "pictures" else [],
                    "task": task,
                    "condition": condition,
                    "order": order,
                })
        if max_items and len(seen) >= max_items:
            break
    return trials


def cmd_run(args: argparse.Namespace) -> None:
    from levante_bench.runtime.api import load_model
    from levante_bench.runtime.modeling import resolve_model_config

    trials = [t for task in TASKS for t in build_trials(task, args.version, args.max_items)]
    print(f"{len(trials)} trials, {len({t['item_uid'] for t in trials})} items")
    print(trials[0]["prompt"], trials[6]["prompt"], sep="\n")
    model = load_model(args.model, model_overrides={"size": args.size}, device=args.device)
    # Same answer length as the benchmark; Qwen reasons before it answers.
    max_new_tokens = resolve_model_config(args.model, {"size": args.size}).get("max_new_tokens", 1024)
    for t in trials:
        t["max_new_tokens"] = int(max_new_tokens)
    results = []
    for start in range(0, len(trials), args.batch_size):
        results += model.evaluate_trials_batch(trials[start:start + args.batch_size])
        print(f"{len(results)}/{len(trials)}", flush=True)
    rows = []
    for t, res in zip(trials, results, strict=True):
        letter = res.get("predicted_label")
        rows.append({
            "model": f"{args.model}-{args.size}", "task": t["task"], "item": t["item_uid"],
            "condition": t["condition"], "order": t["order"], "letter": letter,
            "option": t["options"][LETTERS.index(letter)] if letter in LETTERS else None,
            "options": "|".join(sorted(t["options"])), "raw": str(res.get("generated_text"))[:200],
        })
    suffix = "_test" if args.max_items else ""
    out = OUT_DIR / f"shared_errors_forced_{args.model}-{args.size}{suffix}.csv"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    print(df.groupby(["task", "condition"])["option"].agg(answered=lambda s: s.notna().mean(), trials="size"))
    print(f"wrote {out}")


def cmd_compare(args: argparse.Namespace) -> None:
    from shared_errors import compare, normalize_option, share_r, shares

    files = [f for f in sorted(OUT_DIR.glob("shared_errors_forced_*.csv")) if not f.stem.endswith(("_test", "_metrics"))]
    if not files:
        raise SystemExit("No results found. Run the 'run' command first.")
    forced = pd.concat([pd.read_csv(f) for f in files])
    children = pd.read_csv(OUT_DIR / "shared_errors_counts.csv", dtype={"option": str})
    children = children[(children["group"] == "children:all") & (children["child_error_rate"] >= args.min_child_error)]
    child = children.set_index(["task", "item", "option"])["errors"]
    # The dataset writes vocab__acorn where the children's data has vocab_acorn.
    forced["item"] = forced["item"].str.replace("__", "_")
    known = set(zip(children["task"], children["item"]))
    for task, items in forced.groupby("task")["item"]:
        if not any((task, i) in known for i in items.unique()):
            raise SystemExit(f"No {task} items match the children's data.")
    rng = np.random.default_rng(args.seed)
    rows = []
    for (model, task), d in forced.groupby(["model", "task"]):
        kids, picks = [], {c: [] for c in CONDITIONS}
        for item, g in d.groupby("item"):
            options = g["options"].iloc[0].split("|")
            if (task, item) not in known:
                continue
            kid = child.loc[[(task, item, normalize_option(o)) for o in options]].to_numpy()
            pick = {c: g.loc[g["condition"] == c, "option"].value_counts().reindex(options).fillna(0).to_numpy() for c in CONDITIONS}
            if kid.sum() < args.min_errors or any(p.sum() == 0 for p in pick.values()):
                continue
            kids.append(kid)
            for c in CONDITIONS:
                picks[c].append(pick[c])
        kids_arr = np.array(kids, dtype=float)
        arr = {c: np.array(p, dtype=float) for c, p in picks.items()}
        for c in CONDITIONS:
            rows.append({"model": model, "task": task, "comparison": f"{c} vs children", **compare(arr[c], kids_arr, rng, args.n_boot)})
        if len(kids_arr) >= 8:
            # Same resampled items in both conditions, so the difference is paired.
            idx = rng.integers(0, len(kids_arr), (args.n_boot, len(kids_arr)))
            k, p, w = shares(kids_arr), shares(arr["pictures"]), shares(arr["labels"])
            diff = share_r(p[idx], k[idx]) - share_r(w[idx], k[idx])
            rows.append({
                "model": model, "task": task, "comparison": "pictures minus labels", "n_items": len(k),
                "r": float(share_r(p, k) - share_r(w, k)),
                "r_lo": np.nanquantile(diff, 0.025), "r_hi": np.nanquantile(diff, 0.975),
            })
    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "shared_errors_forced_metrics.csv", index=False)
    cols = ["model", "task", "comparison", "n_items", "top_agree", "r", "r_lo", "r_hi", "r_p"]
    print(out.reindex(columns=cols).round(3).to_string(index=False))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--size", required=True)
    r.add_argument("--version", default="v1")
    r.add_argument("--device", default="auto")
    r.add_argument("--batch-size", type=int, default=6, help="6 = the orders of one item in one condition")
    r.add_argument("--max-items", type=int, help="Items per task, for a quick test")
    r.set_defaults(func=cmd_run)
    c = sub.add_parser("compare")
    c.add_argument("--min-child-error", type=float, default=0.10)
    c.add_argument("--min-errors", type=int, default=10)
    c.add_argument("--n-boot", type=int, default=2000)
    c.add_argument("--seed", type=int, default=0)
    c.set_defaults(func=cmd_compare)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
