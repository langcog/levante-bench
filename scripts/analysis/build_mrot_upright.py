#!/usr/bin/env python3
"""Build two mental-rotation data roots for the upright-reference test.

upright: each reference is turned back by its nominal angle.
asgiven: each reference keeps its angle but goes through the same canvas and
         re-save, so image processing cannot explain a difference.

Options, item list and file names are unchanged, so the normal runner works
with data_root pointed at either folder. Run from the repo root:

    python scripts/analysis/build_mrot_upright.py
"""

import re
import shutil
from pathlib import Path

import pandas as pd
from PIL import Image

SRC = Path("data/assets")
OUT = Path("data/mrot_upright")
VISUAL = Path("v1/visual/mental-rotation")


def redraw(path: Path, turn: float) -> Image.Image:
    """Rotate counterclockwise by `turn` on a white square that fits any angle."""
    image = Image.open(path).convert("RGB")
    side = int((image.width**2 + image.height**2) ** 0.5) + 2
    canvas = Image.new("RGB", (side, side), "white")
    canvas.paste(image, ((side - image.width) // 2, (side - image.height) // 2))
    return canvas.rotate(turn, resample=Image.Resampling.BICUBIC, fillcolor="white")


def main() -> None:
    manifest = pd.read_csv(SRC / "manifest.csv")
    items = manifest[manifest["task"] == "mental-rotation"]
    references = sorted(items["prompt_image"].unique())
    options = sorted(set(items["answer"]) | set(items["response_alternatives"]))
    assert not set(references) & set(options), "a reference is also an option"

    for condition in ("upright", "asgiven"):
        assets = OUT / condition / "assets"
        images = assets / VISUAL
        images.mkdir(parents=True, exist_ok=True)
        shutil.copy2(SRC / "manifest.csv", assets / "manifest.csv")
        for name in options:
            shutil.copy2(SRC / VISUAL / f"{name}.webp", images / f"{name}.webp")
        for name in references:
            # References are turned counterclockwise by the angle in the name.
            angle = int(re.search(r"-(\d{3})$", name).group(1))
            turn = -angle if condition == "upright" else 0
            redraw(SRC / VISUAL / f"{name}.webp", turn).save(
                images / f"{name}.webp", lossless=True
            )
        print(f"{condition}: {len(references)} references, {len(options)} options -> {images}")


if __name__ == "__main__":
    main()
