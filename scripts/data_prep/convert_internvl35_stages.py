#!/usr/bin/env python3
"""Convert InternVL3.5 training-stage checkpoints to the format our adapter loads.

OpenGVLab publishes the stages (Pretrained, Instruct, MPO, final) only in the
original InternVLChatModel layout. The `internvl35` adapter loads the `-HF`
layout, which holds the same weights under other names, with the vision q/k/v
stored separately. Config, tokenizer and processor come from the `-HF` repo, so
every stage is prompted identically.

The final stage is converted first and must equal the published `-HF` weights
exactly; otherwise nothing else is converted.

Run from the repo root:
  .venv/bin/python scripts/data_prep/convert_internvl35_stages.py --size 1B
"""

import argparse
import json
import re
import shutil
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import Qwen2TokenizerFast

STAGES = {
    "Final": "",
    "Pretrained": "-Pretrained",
    "Instruct": "-Instruct",
    "MPO": "-MPO",
}

RENAMES = [
    (r"^mlp1\.0\.", "multi_modal_projector.layer_norm."),
    (r"^mlp1\.1\.", "multi_modal_projector.linear_1."),
    (r"^mlp1\.3\.", "multi_modal_projector.linear_2."),
    (r"^vision_model\.embeddings\.class_embedding$", "vision_tower.embeddings.cls_token"),
    (r"^vision_model\.embeddings\.patch_embedding\.", "vision_tower.embeddings.patch_embeddings.projection."),
    (r"^vision_model\.embeddings\.position_embedding$", "vision_tower.embeddings.position_embeddings"),
    (r"^vision_model\.encoder\.layers\.", "vision_tower.encoder.layer."),
    (r"^(vision_tower\..*)\.attn\.proj\.", r"\1.attention.projection_layer."),
    (r"^(vision_tower\..*)\.ls1$", r"\1.lambda_1"),
    (r"^(vision_tower\..*)\.ls2$", r"\1.lambda_2"),
    (r"^(vision_tower\..*)\.norm1\.", r"\1.layernorm_before."),
    (r"^(vision_tower\..*)\.norm2\.", r"\1.layernorm_after."),
]


def convert_tensor(name: str, tensor: torch.Tensor) -> dict[str, torch.Tensor]:
    """Map one original tensor to its HF name(s)."""
    for pattern, replacement in RENAMES:
        name = re.sub(pattern, replacement, name)
    if ".attn.qkv." in name:
        return {
            name.replace(".attn.qkv.", f".attention.{part}_proj."): chunk.clone()
            for part, chunk in zip("qkv", tensor.chunk(3, dim=0))
        }
    return {name: tensor}


def read_shapes(model_dir: Path) -> dict[str, tuple[Path, list[int]]]:
    """Return tensor name -> (file, shape) for all safetensors in a directory."""
    shapes = {}
    for path in sorted(model_dir.glob("*.safetensors")):
        with safe_open(path, framework="pt") as f:
            for key in f.keys():
                shapes[key] = (path, f.get_slice(key).get_shape())
    return shapes


def check_tokenizer(stage_dir: Path, hf_dir: Path) -> None:
    """Every stage token must have the same id in the shared HF tokenizer."""
    # Explicit class: the stage repos have no tokenizer.json, which AutoTokenizer
    # needs in transformers 5.
    stage = Qwen2TokenizerFast.from_pretrained(stage_dir)
    shared = Qwen2TokenizerFast.from_pretrained(hf_dir)
    shared_vocab = shared.get_vocab()
    changed = [t for t, i in stage.get_vocab().items() if shared_vocab.get(t) != i]
    if changed:
        raise SystemExit(f"Tokenizer ids differ from the -HF repo: {changed[:10]}")
    sample = "Which picture shows a dog? Answer A, B, C, or D. 3/4 yes no"
    if stage.encode(sample) != shared.encode(sample):
        raise SystemExit("Tokenizers split text differently.")


def convert(stage_dir: Path, hf_dir: Path, out_dir: Path) -> None:
    """Write a converted copy of stage_dir, checked against the -HF tensor list."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in hf_dir.iterdir():
        if path.is_file() and "safetensors" not in path.name:
            shutil.copy(path, out_dir / path.name)

    weight_map = {}
    total_size = 0
    for shard in sorted(stage_dir.glob("*.safetensors")):
        converted = {}
        with safe_open(shard, framework="pt") as f:
            for key in f.keys():
                converted.update(convert_tensor(key, f.get_tensor(key)))
        save_file(converted, out_dir / shard.name, metadata={"format": "pt"})
        weight_map.update({key: shard.name for key in converted})
        total_size += sum(t.numel() * t.element_size() for t in converted.values())
    if len(set(weight_map.values())) > 1:
        index = {"metadata": {"total_size": total_size}, "weight_map": weight_map}
        (out_dir / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))

    expected = {k: shape for k, (_, shape) in read_shapes(hf_dir).items()}
    actual = {k: shape for k, (_, shape) in read_shapes(out_dir).items()}
    if expected != actual:
        diff = [k for k in expected.keys() | actual.keys() if expected.get(k) != actual.get(k)]
        raise SystemExit(f"{out_dir.name}: tensors do not match the -HF layout: {sorted(diff)[:10]}")


def count_different(a_dir: Path, b_dir: Path) -> int:
    """Number of tensors whose values differ between two HF-layout directories."""
    a, b = read_shapes(a_dir), read_shapes(b_dir)
    different = 0
    for key, (a_path, _) in a.items():
        with safe_open(a_path, framework="pt") as fa, safe_open(b[key][0], framework="pt") as fb:
            different += not torch.equal(fa.get_tensor(key), fb.get_tensor(key))
    return different


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--size", default="1B")
    parser.add_argument("--out-root", type=Path, default=Path("local_data/internvl35_stages"))
    args = parser.parse_args()

    base = f"OpenGVLab/InternVL3_5-{args.size}"
    hf_dir = Path(snapshot_download(f"{base}-HF"))
    n_tensors = len(read_shapes(hf_dir))

    for stage, suffix in STAGES.items():
        stage_dir = Path(snapshot_download(base + suffix, ignore_patterns=["examples/*"]))
        out_dir = args.out_root / f"{args.size}-{stage}"
        check_tokenizer(stage_dir, hf_dir)
        convert(stage_dir, hf_dir, out_dir)
        different = count_different(out_dir, hf_dir)
        print(f"{stage}: {different}/{n_tensors} tensors differ from -HF ({stage_dir.name})", flush=True)
        if stage == "Final" and different:
            raise SystemExit("Converted final model does not equal the published -HF weights.")
        if stage != "Final" and not different:
            raise SystemExit(f"{stage} is identical to the final model; expected different weights.")


if __name__ == "__main__":
    main()
