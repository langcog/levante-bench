#!/usr/bin/env python3
"""Put new-prompt math into a results/v1-1/v1 model folder, or take math out of it.

Run from the repo root. Nothing changes without --apply.

  python3 scripts/analysis/replace_math.py MODEL --new RUNS_DIR [--apply]
  python3 scripts/analysis/replace_math.py MODEL --remove [--apply]

RUNS_DIR holds the fixed-order run, in baseline/ or directly, and 0001, 0002, ...
Old math that results/v1 doesn't also have is saved in results/v1-1/old_math_prompts.
"""

import argparse
import csv
import json
import shutil
from pathlib import Path

RESULTS = Path("results")
V11 = RESULTS / "v1-1" / "v1"
SAVED = RESULTS / "v1-1" / "old_math_prompts"
TASK = "egma-math"
FILES = [f"{TASK}.csv", f"{TASK}.npy", f"{TASK}-by-type.csv"]
CACHE = Path("cache") / "responses.json"


def rows(run: Path) -> list[dict]:
    with open(run / f"{TASK}.csv", newline="") as f:
        return list(csv.DictReader(f))


def uids(run: Path) -> list[str]:
    return sorted(r["item_uid"] for r in rows(run))


def unreadable(run: Path) -> int:
    answers = ("predicted_label", "predicted_value", "predicted_slider_position")
    return sum(not any(r.get(k) for k in answers) for r in rows(run))


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False))


def summary_lines(run: Path) -> list[str]:
    path = run / "summary.csv"
    return path.read_text().splitlines() if path.exists() else ["task_id,accuracy"]


def check(old: Path | None, new: Path) -> None:
    """Stop if a new run isn't comparable with the run it replaces."""
    items = uids(new)
    if len(items) != len(set(items)):
        print(f"  note: {new} repeats an item")
    if old is None:
        return
    if items != uids(old):
        raise SystemExit(f"{new} and {old} have different items")
    a, b = (json.loads((d / "metadata.json").read_text()) for d in (old, new))
    if a.get("prompt_language") != b.get("prompt_language"):
        raise SystemExit(f"{new} and {old} are in different languages")
    if a.get("true_random_option_order") != b.get("true_random_option_order"):
        # Two SmolVLM2 "baselines" used random order. Any other mismatch is a mistake.
        if old.name != "baseline" or b.get("true_random_option_order"):
            raise SystemExit(f"{new} and {old} differ in option order")
        print(f"  note: {old} used random option order; its new math is fixed-order")


def save_old(run: Path) -> None:
    rel = run.relative_to(V11)
    names = [*FILES, "summary.csv", "metadata.json", CACHE]
    names = [n for n in names if (run / n).exists()]
    paper = RESULTS / "v1" / rel
    if all((paper / n).exists() and (paper / n).read_bytes() == (run / n).read_bytes() for n in names):
        return
    if (SAVED / rel).exists():
        raise SystemExit(f"{SAVED / rel} already exists")
    for name in names:
        (SAVED / rel / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(run / name, SAVED / rel / name)


def update_summary(run: Path, new: Path | None) -> None:
    header, *lines = summary_lines(run)
    lines = [x for x in lines if not x.startswith(f"{TASK},")]
    if new:
        lines = [x for x in summary_lines(new) if x.startswith(f"{TASK},")] + lines
    (run / "summary.csv").write_text("\n".join([header, *lines]) + "\n")


def add(run: Path, new: Path) -> None:
    """Put a math run where there was none. Some baseline folders hold only a summary."""
    has_summary = (run / "summary.csv").exists()
    if has_summary:
        save_old(run)
    (run / "cache").mkdir(parents=True, exist_ok=True)
    for name in [*FILES, CACHE]:
        if (new / name).exists():
            shutil.copy2(new / name, run / name)
    # The dashboard shows baseline summaries, so a math-only one would become the model's row.
    if has_summary or run.name != "baseline":
        update_summary(run, new)
    meta = json.loads((new / "metadata.json").read_text())
    write_json(run / "metadata.json", {**meta, "task_sources": {TASK: source(new)}})


def replace(run: Path, new: Path | None) -> None:
    """Swap the math in one run folder for the math in `new`, or just remove it."""
    save_old(run)
    old_items = set(uids(run))
    for name in FILES:
        (run / name).unlink(missing_ok=True)
        if new and (new / name).exists():
            shutil.copy2(new / name, run / name)

    update_summary(run, new)

    if (run / CACHE).exists():
        cache = json.loads((run / CACHE).read_text())
        cache = {k: v for k, v in cache.items() if v.get("item_uid") not in old_items}
        if new:
            cache.update(json.loads((new / CACHE).read_text()))
        write_json(run / CACHE, cache)

    meta = json.loads((run / "metadata.json").read_text())
    if new:
        meta.setdefault("task_sources", {})[TASK] = source(new)
    else:
        meta["tasks"] = [t for t in meta.get("tasks", []) if t != TASK]
        meta.get("task_sources", {}).pop(TASK, None)
    write_json(run / "metadata.json", meta)


def source(new: Path) -> dict:
    meta = json.loads((new / "metadata.json").read_text())
    keys = ("job_id", "run_seed", "true_random_option_order", "thinking_budget", "max_new_tokens", "use_json_format")
    keys = [k for k in keys if k != "job_id" or k in meta]
    return {"path": str(new), "math_prompts": "new", **{k: meta.get(k) for k in keys}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--new", type=Path)
    action.add_argument("--remove", action="store_true")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()

    folder = V11 / args.model
    # rglob: a few runs sit in a job folder inside the model folder.
    old = {str(p.parent.relative_to(folder)): p.parent for p in sorted(folder.rglob(f"{TASK}.csv"))}
    if args.remove:
        plan = [(run, None) for run in old.values()]
        extra = []
    else:
        base = args.new / "baseline" if (args.new / "baseline").is_dir() else args.new
        new = [p.parent for p in sorted(args.new.glob(f"[0-9]*/{TASK}.csv"))]
        old_base = old.pop("baseline", None)
        targets = list(old.values())
        plan = [(old_base, base)] if old_base else []
        plan += [(run, new[i] if i < len(new) else None) for i, run in enumerate(targets)]
        extra = [] if old_base else [(folder / "baseline", base)]
        number = max([int(p.name) for p in folder.glob("[0-9]*") if p.name.isdigit()], default=0)
        extra += [(folder / f"{number + i:04d}", run) for i, run in enumerate(new[len(targets):], 1)]
        for run, source_run in plan + extra:
            if source_run:
                check(run if (run / "metadata.json").exists() else None, source_run)

    for run, source_run in plan + extra:
        detail = f"{source_run} ({unreadable(source_run)} unreadable)" if source_run else "math removed"
        print(f"{run.relative_to(V11)} <- {detail}{'' if (run / 'metadata.json').exists() else ', math-only folder'}")
    if not args.apply:
        print("Nothing changed; add --apply.")
        return
    for run, source_run in plan:
        replace(run, source_run)
    for run, source_run in extra:
        add(run, source_run)


if __name__ == "__main__":
    main()
