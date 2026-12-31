"""Stories-with-scenes adapter stays separate from the paper Stories path."""

from __future__ import annotations

from pathlib import Path

import pytest

from levante_bench.config import get_task_def
from levante_bench.tasks import get_task_dataset
from levante_bench.tasks.theory_of_mind_images import TheoryOfMindImagesDataset
from levante_bench.tasks.theory_of_mind_manifest import TheoryOfMindDataset

DATA_ROOT = Path("data")
pytestmark = pytest.mark.skipif(
    not (DATA_ROOT / "assets" / "v1" / "corpus" / "theory-of-mind").exists(),
    reason="Stories corpus is a local asset.",
)


def _dataset(task_id: str, language: str = "en"):
    task_def = get_task_def(
        task_id,
        "v1",
        data_root=DATA_ROOT,
        task_overrides={"prompt_language": language},
    )
    dataset_cls = get_task_dataset(task_id)
    assert dataset_cls is not None
    return dataset_cls(task_def=task_def, version="v1", data_root=DATA_ROOT)


def test_paper_stories_path_still_sends_answer_pictures_only() -> None:
    dataset = _dataset("theory-of-mind")
    trial = dataset[0]
    assert isinstance(dataset, TheoryOfMindDataset)
    assert trial["context_image_paths"] == []
    assert trial["option_image_paths"]
    assert "<image0>" not in trial["prompt"]
    assert "A: <image1>" in trial["prompt"]


def test_stories_images_interleave_scene_pictures_then_answers() -> None:
    dataset = _dataset("theory-of-mind-images")
    trial = dataset[0]
    assert isinstance(dataset, TheoryOfMindImagesDataset)
    scene_names = [Path(path).stem for path in trial["context_image_paths"]]
    assert scene_names == ["1a", "1b", "1c"]
    assert "<image0>" in trial["prompt"]
    assert "<image1>" in trial["prompt"]
    assert "<image2>" in trial["prompt"]
    assert "A: <image3>" in trial["prompt"]
    assert "B: <image4>" in trial["prompt"]
    assert "Here is Madison." in trial["prompt"]
    assert "Where will Madison look for her book first?" in trial["prompt"]
    assert len(trial["option_image_paths"]) == 2
    assert trial["context_type"] == "multi_image"
    assert trial["option_type"] == "image"


def test_stories_images_cover_every_item_and_keep_scene_files() -> None:
    dataset = _dataset("theory-of-mind-images")
    assert len(dataset) == 37
    for idx in range(len(dataset)):
        trial = dataset[idx]
        assert trial["context_image_paths"], trial["item_uid"]
        assert "<image0>" in trial["prompt"]
        for path in trial["context_image_paths"] + trial["option_image_paths"]:
            assert Path(path).is_file(), path

    ethan = next(
        dataset[i]
        for i in range(len(dataset))
        if dataset[i]["item_uid"] == "tom_moral_reasoning_reality_check_2"
    )
    assert [Path(path).stem for path in ethan["context_image_paths"]][-1] == "2f_new2"
    maria = next(
        dataset[i]
        for i in range(len(dataset))
        if dataset[i]["item_uid"] == "tom_second_order_false_belief_2_"
    )
    assert "What does Maria tell dad?" in maria["prompt"]
    assert [Path(path).stem for path in maria["context_image_paths"]][-1] == "6d_new2"


def test_stories_images_use_translated_story_lines() -> None:
    dataset = _dataset("theory-of-mind-images", language="es")
    trial = dataset[0]
    assert "Esta es Marisol." in trial["prompt"]
    assert "¿Dónde buscará Marisol su libro primero?" in trial["prompt"]
    assert "Responde con A ó B." in trial["prompt"]
    assert "Where will Madison" not in trial["prompt"]
