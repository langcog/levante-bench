"""Compare math-prompt reruns with the results/v1 paper baselines.

Writes results/math_new_prompts/comparison.csv. New Sherlock scores come from
fetched job folders. Gemini scores come from results/math_new_prompts/v1.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FETCH = Path.home() / "levante-sherlock-results"
BASE = ROOT / "results" / "v1"
NEW_GEMINI = ROOT / "results" / "math_new_prompts" / "v1"
OUT = ROOT / "results" / "math_new_prompts" / "comparison.csv"
JOBMAP = Path("/tmp/math_rerun_jobmap.json")

# Paper Figure 2 sizes, plus Ministral and the Gemini folders used here.
MODELS = {
    "smolvlm2-256M": ("SmolVLM 2", "SmolVLM 2 256M", 256e6),
    "smolvlm2-500M": ("SmolVLM 2", "SmolVLM 2 500M", 500e6),
    "smolvlm2-2.2B": ("SmolVLM 2", "SmolVLM 2 2.2B", 2.2e9),
    "qwen35-0.8B": ("Qwen 3.5", "Qwen 3.5 0.8B", 0.8e9),
    "qwen35-2B": ("Qwen 3.5", "Qwen 3.5 2B", 2e9),
    "qwen35-4B": ("Qwen 3.5", "Qwen 3.5 4B", 4e9),
    "qwen35-9B": ("Qwen 3.5", "Qwen 3.5 9B", 9e9),
    "qwen35-27B": ("Qwen 3.5", "Qwen 3.5 27B", 27e9),
    "tinyllava-2.4B": ("TinyLLaVA", "TinyLLaVA 2.4B", 2.4e9),
    "tinyllava-3.1B": ("TinyLLaVA", "TinyLLaVA 3.1B", 3.1e9),
    "internvl35-1B": ("InternVL 3.5", "InternVL 3.5 1B", 1e9),
    "internvl35-2B": ("InternVL 3.5", "InternVL 3.5 2B", 2e9),
    "internvl35-4B": ("InternVL 3.5", "InternVL 3.5 4B", 4e9),
    "internvl35-8B": ("InternVL 3.5", "InternVL 3.5 8B", 8e9),
    "internvl35-14B": ("InternVL 3.5", "InternVL 3.5 14B", 14e9),
    "internvl35-38B": ("InternVL 3.5", "InternVL 3.5 38B", 38e9),
    "gemma4-E2B-it": ("Gemma 4", "Gemma 4 E2B", 5.1e9),
    "gemma4-E4B-it": ("Gemma 4", "Gemma 4 E4B", 8e9),
    "gemma4-26B-A4B-it": ("Gemma 4", "Gemma 4 A4B", 26e9),
    "gemma4-31B-it": ("Gemma 4", "Gemma 4 31B", 31e9),
    "ministral-3B": ("Ministral 3", "Ministral 3 3B", 3e9),
    "ministral-8B": ("Ministral 3", "Ministral 3 8B", 8e9),
    "ministral-14B": ("Ministral 3", "Ministral 3 14B", 14e9),
    "gemini_pro": ("Gemini 3 Flash", "Gemini 3 Flash", 1e12),
    "gemini_3_flash_preview": ("Gemini 3 Flash", "Gemini 3 Flash preview", 1e12),
    "gemini3_flash": ("Gemini 3 Flash", "Gemini 3 Flash", 1e12),
    "molmo2-O-7B": ("Molmo 2", "Molmo2 O-7B", 7e9),
}


def _math_accuracy(summary: Path) -> float | None:
    if not summary.is_file():
        return None
    with summary.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("task_id") == "egma-math":
                return float(row["accuracy"])
    return None


def _baseline_scores(folder: Path) -> list[float]:
    scores: list[float] = []
    if not folder.is_dir():
        return scores
    top = _math_accuracy(folder / "summary.csv")
    run_dirs = [
        path
        for path in sorted(folder.iterdir())
        if path.is_dir() and path.name[:1].isdigit()
    ]
    if run_dirs:
        for path in run_dirs:
            acc = _math_accuracy(path / "summary.csv")
            if acc is not None:
                scores.append(acc)
        return scores
    if top is not None:
        scores.append(top)
        return scores
    baseline = folder / "baseline" / "summary.csv"
    acc = _math_accuracy(baseline)
    if acc is not None:
        scores.append(acc)
    return scores


def _split_label(label: str) -> tuple[str, str]:
    if label.endswith("-de"):
        return label[:-3], "de"
    if label.endswith("-es"):
        return label[:-3], "es"
    return label, "en"


def _new_sherlock_rows() -> list[dict]:
    jobs = json.loads(JOBMAP.read_text(encoding="utf-8"))
    rows = []
    for job in jobs:
        matches = list((FETCH / job["job"]).rglob("summary.csv"))
        if len(matches) != 1:
            continue
        label = matches[0].parts[-4]
        model, language = _split_label(label)
        acc = _math_accuracy(matches[0])
        if acc is None:
            continue
        rows.append(
            {
                "source": "sherlock",
                "job": job["job"],
                "model": model,
                "language": language,
                "new_accuracy": acc,
                "new_path": str(matches[0]),
            }
        )
    return rows


def _new_gemini_rows() -> list[dict]:
    mapping = [
        ("gemini_pro", "en", NEW_GEMINI / "gemini_pro" / "0002"),
        ("gemini_pro", "de", NEW_GEMINI / "gemini_pro-de" / "0001"),
        ("gemini_pro", "es", NEW_GEMINI / "gemini_pro-es" / "0001"),
        ("gemini3_flash", "en", NEW_GEMINI / "gemini3_flash" / "0001"),
    ]
    rows = []
    for model, language, folder in mapping:
        acc = _math_accuracy(folder / "summary.csv")
        if acc is None:
            continue
        rows.append(
            {
                "source": "gemini",
                "job": "",
                "model": model,
                "language": language,
                "new_accuracy": acc,
                "new_path": str(folder / "summary.csv"),
            }
        )
    return rows


def _baseline_folder(model: str, language: str) -> Path:
    if model == "gemini3_flash":
        model = "gemini_3_flash_preview"
    name = model if language == "en" else f"{model}-{language}"
    return BASE / name


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows = _new_sherlock_rows() + _new_gemini_rows()
    fieldnames = [
        "source",
        "job",
        "model",
        "model_class",
        "model_name",
        "n_params",
        "language",
        "paper_model",
        "baseline_n",
        "baseline_accuracy",
        "new_accuracy",
        "delta",
        "new_path",
    ]
    with OUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in sorted(rows, key=lambda r: (r["language"], r["model"])):
            info = MODELS.get(row["model"], ("", row["model"], ""))
            scores = _baseline_scores(_baseline_folder(row["model"], row["language"]))
            baseline = sum(scores) / len(scores) if scores else None
            paper = row["model"] not in {"tinyllava-2.4B", "molmo2-O-7B"}
            writer.writerow(
                {
                    **row,
                    "model_class": info[0],
                    "model_name": info[1],
                    "n_params": info[2],
                    "paper_model": paper,
                    "baseline_n": len(scores),
                    "baseline_accuracy": "" if baseline is None else f"{baseline:.4f}",
                    "new_accuracy": f"{row['new_accuracy']:.4f}",
                    "delta": ""
                    if baseline is None
                    else f"{row['new_accuracy'] - baseline:.4f}",
                }
            )
    print(f"wrote {OUT} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
