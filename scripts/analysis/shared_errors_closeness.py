#!/usr/bin/env python3
"""Is the wrong answer children and models share just the one closest to the right answer?

Measures how close each wrong option is to the correct one, by picture (CLIP
image encoder) and by name (CLIP and MiniLM text encoders, shared words), then
asks how often each group's top wrong answer is the closest one, and how much
agreement is left once closeness is accounted for: by regression ("residual"),
and by setting the closest option aside and comparing how errors split between
the other two ("rest").

Run from the repo root, after shared_errors.py and shared_errors_explain.py:
  python scripts/analysis/shared_errors_closeness.py
Writes results/analysis/shared_errors_closeness_{top,residual,rest}.csv.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from estimate_model_irt_ability import canonical_uid
from shared_errors import normalize_option, share_r
from shared_errors_explain import text_similarity
from shared_errors_forced import OUT_DIR, REPO_ROOT, TASKS, label_text

MEASURES = {
    "picture": ["sim_picture"],
    "name": ["sim_clip", "sim_minilm", "shared_words"],
    "picture and name": ["sim_picture", "sim_clip", "sim_minilm", "shared_words"],
}
MIN_CHILD_ERROR, MIN_ERRORS, N_BOOT = 0.10, 10, 2000


def load_options() -> pd.DataFrame:
    """One row per wrong option, with the picture and name of it and of the answer."""
    from levante_bench.config import get_task_def
    from levante_bench.tasks import get_task_dataset

    data_root = REPO_ROOT / "data"
    rows = []
    for task in TASKS:
        dataset = get_task_dataset(task)(
            task_def=get_task_def(task, "v1", data_root=data_root), version="v1", data_root=data_root
        )
        for i in range(len(dataset)):
            t = dataset[i]
            right = t["option_labels"].index(t["correct_label"])
            for j, (option, path) in enumerate(zip(t["options"], t["option_image_paths"])):
                if j != right:
                    rows.append({
                        "task": task, "item": canonical_uid(t["item_uid"]), "option": normalize_option(option),
                        "name": label_text(option), "answer_name": label_text(t["options"][right]),
                        "path": path, "answer_path": t["option_image_paths"][right],
                    })
    return pd.DataFrame(rows).drop_duplicates(["task", "item", "option"])


def picture_similarity(df: pd.DataFrame) -> list[float]:
    import torch
    from PIL import Image
    from transformers import CLIPImageProcessor, CLIPModel

    name = "openai/clip-vit-base-patch32"
    processor, model = CLIPImageProcessor.from_pretrained(name), CLIPModel.from_pretrained(name).eval()
    paths = sorted(set(df["path"]) | set(df["answer_path"]))
    vec = {}
    with torch.no_grad():
        for start in range(0, len(paths), 32):
            chunk = paths[start:start + 32]
            pixels = processor([Image.open(p).convert("RGB") for p in chunk], return_tensors="pt")
            emb = model.visual_projection(model.vision_model(**pixels).pooler_output)
            vec.update(zip(chunk, torch.nn.functional.normalize(emb, dim=-1).numpy()))
    return [float(vec[a] @ vec[b]) for a, b in zip(df["path"], df["answer_path"])]


def add_closeness(df: pd.DataFrame) -> pd.DataFrame:
    df = df.reset_index(drop=True)
    df["sim_picture"] = picture_similarity(df)
    sims = text_similarity(df[["answer_name", "name"]].set_axis(["answer", "option"], axis=1))
    df["sim_clip"], df["sim_minilm"] = sims["sim_clip"].to_numpy(), sims["sim_minilm"].to_numpy()
    words = [(set(a.split()), set(b.split())) for a, b in zip(df["name"], df["answer_name"])]
    df["shared_words"] = [len(a & b) / len(a | b) for a, b in words]
    return df


def residual_r(s: np.ndarray, k: np.ndarray, x: np.ndarray) -> float:
    xi = x.reshape(-1, x.shape[2])
    a, b = (s - 1 / 3).ravel(), (k - 1 / 3).ravel()
    ra, rb = (y - xi @ np.linalg.lstsq(xi, y, rcond=None)[0] for y in (a, b))
    return float(ra @ rb / np.sqrt((ra @ ra) * (rb @ rb)))


def rest_row(s: np.ndarray, k: np.ndarray, c: np.ndarray, rng: np.random.Generator) -> dict:
    """Agreement on the two options that are not the closest one (column c)."""
    keep = np.array([[j for j in range(3) if j != i] for i in c])
    a, b = (np.take_along_axis(v, keep, axis=1) for v in (s, k))
    ok = (a.sum(axis=1) > 0) & (b.sum(axis=1) > 0)
    a, b = (v[ok, 0] / v[ok].sum(axis=1) - 0.5 for v in (a, b))

    def r(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return (x * y).sum(axis=-1) / np.sqrt((x**2).sum(axis=-1) * (y**2).sum(axis=-1))

    n = len(a)
    idx = rng.integers(0, n, (N_BOOT, n))
    boot, null = r(a[idx], b[idx]), r(a, b * rng.choice([-1, 1], (N_BOOT, n)))
    return {
        "items": n, "same_preferred": (np.sign(a) == np.sign(b)).mean(), "r": r(a, b),
        "lo": np.quantile(boot, 0.025), "hi": np.quantile(boot, 0.975),
        "p": (1 + (null >= r(a, b)).sum()) / (N_BOOT + 1),
    }


def main() -> None:
    counts = pd.read_csv(OUT_DIR / "shared_errors_counts.csv", dtype={"option": str})
    counts = counts[counts["task"].isin(TASKS) & (counts["child_error_rate"] >= MIN_CHILD_ERROR)]
    errors = counts.pivot_table(index=["task", "item", "option"], columns="group", values="errors").reset_index()
    df = errors.merge(add_closeness(load_options()), on=["task", "item", "option"], how="inner")
    df = df[df.groupby(["task", "item"])["option"].transform("size") == 3].sort_values(["task", "item", "option"])
    rng = np.random.default_rng(0)
    tops, residuals, rests = [], [], []
    for task, d in df.groupby("task"):
        kids, mods = (d[g].to_numpy().reshape(-1, 3) for g in ("children:all", "models:en"))
        ok = (kids.sum(axis=1) >= MIN_ERRORS) & (mods.sum(axis=1) >= MIN_ERRORS)
        k, s = (v[ok] / v[ok].sum(axis=1, keepdims=True) for v in (kids, mods))
        n = len(k)
        idx = rng.integers(0, n, (N_BOOT, n))
        k_top, s_top = k.argmax(axis=1), s.argmax(axis=1)

        def z(col: str) -> np.ndarray:
            v = d[col].to_numpy().reshape(-1, 3)[ok]
            return (v - v.mean(axis=1, keepdims=True)) / d[col].std()

        for measure, cols in MEASURES.items():
            cols = [c for c in cols if d[c].std() > 0]  # vocabulary options never share words
            x = np.stack([z(c) for c in cols], axis=2)
            score = x.mean(axis=2)
            closest = score == score.max(axis=1, keepdims=True)
            unique = closest.sum(axis=1) == 1
            c = closest.argmax(axis=1)
            same = unique & (k_top == s_top)
            other = unique & (k_top != c)
            tops.append({
                "task": task, "closeness": measure, "items": int(unique.sum()),
                "child_top_is_closest": (k_top == c)[unique].mean(),
                "model_top_is_closest": (s_top == c)[unique].mean(),
                "shared_items": int(same.sum()), "shared_top_is_closest": (k_top == c)[same].mean(),
                "child_not_closest_items": int(other.sum()),
                "model_agrees_when_not_closest": (s_top == k_top)[other].mean(),
            })
            rows = np.arange(n)
            rests.append({
                "task": task, "closeness": measure,
                "child_errors_on_closest": k[rows, c][unique].mean(),
                "model_errors_on_closest": s[rows, c][unique].mean(),
                **rest_row(s[unique], k[unique], c[unique], rng),
            })
            boot = [residual_r(s[i], k[i], x[i]) for i in idx]
            residuals.append({
                "task": task, "closeness": measure, "items": n, "r_raw": float(share_r(s, k)),
                "r_left": residual_r(s, k, x), "lo": np.quantile(boot, 0.025), "hi": np.quantile(boot, 0.975),
            })
    for name, rows in (("top", tops), ("residual", residuals), ("rest", rests)):
        table = pd.DataFrame(rows)
        table.to_csv(OUT_DIR / f"shared_errors_closeness_{name}.csv", index=False)
        print(f"\n== {name}\n{table.round(2).to_string(index=False)}")


if __name__ == "__main__":
    main()
