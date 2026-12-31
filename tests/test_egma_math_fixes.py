"""Checks for the math prompt and scoring fixes."""

from __future__ import annotations

from pathlib import Path

from levante_bench.data.schema import TaskDef
from levante_bench.models.base import VLMModel
from levante_bench.tasks.egma_math_manifest import (
    EgmaMathDataset,
    localize_math_phrase,
    spell_number,
)


def _dataset(language: str = "en") -> EgmaMathDataset:
    task_def = TaskDef(
        task_id="egma-math",
        benchmark_name="Math",
        internal_name="egma-math",
        corpus_file="math-item-bank.csv",
        prompt_language=language,
    )
    return EgmaMathDataset(task_def=task_def, version="v1", data_root=Path("data"))


def _trial(dataset: EgmaMathDataset, item_uid: str) -> dict:
    for i in range(len(dataset)):
        trial = dataset[i]
        if trial["item_uid"] == item_uid:
            return trial
    raise AssertionError(f"missing item {item_uid}")


def test_spell_number_covers_identification_values() -> None:
    assert spell_number(23, "en") == "twenty-three"
    assert spell_number(23, "de") == "dreiundzwanzig"
    assert spell_number(23, "es") == "veintitrés"
    assert spell_number(108, "en") == "one hundred eight"
    assert spell_number(108, "de") == "einhundertacht"
    assert spell_number(245, "es") == "doscientos cuarenta y cinco"


def test_localize_math_phrase_translates_nouns() -> None:
    assert localize_math_phrase("cars", "de") == "Autos"
    assert localize_math_phrase("apples", "es") == "manzanas"
    assert localize_math_phrase("1 apple", "de") == "1 Apfel"
    assert localize_math_phrase("2 cars", "es") == "2 carros"


def test_number_identification_spells_the_target() -> None:
    trial = _trial(_dataset(), "math_identify_23")
    assert "twenty-three" in trial["prompt"]
    assert "Choose the same number: 23." not in trial["prompt"]
    assert trial["options"]  # choices stay digits
    assert all(option.isdigit() for option in trial["options"])


def test_non_symbolic_identification_sends_card_pictures() -> None:
    trial = _trial(_dataset(), "ns-number-identification-2")
    assert trial["prompt"].startswith("Choose the card that shows 2 cars.")
    assert trial["option_type"] == "image"
    assert len(trial["option_image_paths"]) == len(trial["options"]) == 3
    assert all(Path(path).exists() for path in trial["option_image_paths"])
    assert "<image1>" in trial["prompt"]
    assert "2cars" not in trial["prompt"]

    two_card = _trial(_dataset(), "ns-number-identification-1")
    assert "Answer with A or B." in two_card["prompt"]
    assert "<image3>" not in two_card["prompt"]
    assert len(two_card["option_image_paths"]) == 2


def test_non_symbolic_comparison_sends_card_pictures() -> None:
    trial = _trial(_dataset(), "ns-num-comp-2")
    assert trial["prompt"].startswith("Which card has more apples?")
    assert trial["option_type"] == "image"
    assert len(trial["option_image_paths"]) == 2
    assert "1apple" not in trial["prompt"]
    assert "2apples" not in trial["prompt"]
    assert "<image1>" in trial["prompt"] and "<image2>" in trial["prompt"]


def test_counting_is_scored_as_a_number() -> None:
    trial = _trial(_dataset(), "counting-3")
    assert trial["answer_format"] == "numeric"
    assert trial["target_value"] == 3.0
    assert trial["slider_tolerance"] == 0.5
    assert "Answer with only a numeral." not in trial["prompt"]
    assert trial["context_image_paths"]

    model = VLMModel.__new__(VLMModel)
    scored = model._build_result_from_text(
        trial,
        '{"answer": "3", "reason": "three cars"}',
        "numeric",
    )
    assert scored["is_correct"] is True
    missed = model._build_result_from_text(
        trial,
        '{"answer": "4", "reason": "guess"}',
        "numeric",
    )
    assert missed["is_correct"] is False


def test_legacy_mode_restores_original_broken_prompts(monkeypatch) -> None:
    monkeypatch.setenv("LEVANTE_MATH_FIXES", "none")
    dataset = _dataset()
    counting = _trial(dataset, "counting-3")
    assert counting.get("answer_format") != "numeric"
    assert "Answer with only a numeral." in counting["prompt"]
    compare = _trial(dataset, "ns-num-comp-2")
    assert "1apple" in compare["prompt"] or "2apples" in compare["prompt"]
    assert compare["option_image_paths"] == []
    identify = _trial(dataset, "math_identify_23")
    assert "Choose the same number: 23." in identify["prompt"]


def test_german_and_spanish_math_wording() -> None:
    german = _dataset("de")
    identify = _trial(german, "math_identify_23")
    assert identify["prompt"].startswith("Wähle dieselbe Zahl: dreiundzwanzig.")

    counting = _trial(german, "counting-3")
    assert "Wie viele Autos sind das?" in counting["prompt"]
    assert "cars" not in counting["prompt"]

    spanish = _dataset("es")
    apples = _trial(spanish, "counting-5")
    assert "¿Cuántas manzanas hay?" in apples["prompt"]
    compare = _trial(spanish, "ns-num-comp-2")
    assert compare["prompt"].startswith("¿Cuál carta tiene más manzanas?")
