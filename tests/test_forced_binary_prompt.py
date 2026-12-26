"""Option scoring must not show image filenames, which can name the answer."""

import pytest

from levante_bench.models.base import VLMModel
from levante_bench.models.historic_local import HistoricLocalVLMModel


class RecordingModel(VLMModel):
    def __init__(self):
        super().__init__(model_name="recording", device="cpu")
        self.calls = []

    def load(self):
        pass

    def generate(self, prompt_text, image_paths=None, max_new_tokens=128):
        raise AssertionError("option scoring fell back to free text")

    def score_choices(self, prompt_text, image_paths, choice_texts=("1", "2")):
        self.calls.append((prompt_text, image_paths))
        return {"choice_logits": [float(len(self.calls)), 0.0]}


def _trial(**extra):
    return {
        "trial_id": "t",
        "item_uid": "t",
        "prompt": "Choose the best option. A: <image1>; B: <image2>",
        "options": ["acorn", "coconut"],
        "option_labels": ["A", "B"],
        "correct_label": "B",
        "answer_format": "label",
        **extra,
    }


def test_image_options_hide_filenames(monkeypatch):
    monkeypatch.setenv("FORCE_BINARY_LABEL_SCORING", "1")
    model = RecordingModel()
    paths = ["acorn.webp", "coconut.webp"]
    result = model.evaluate_trial(_trial(option_image_paths=paths))
    assert result["predicted_label"] == "B"
    assert [images for _, images in model.calls] == [[p] for p in paths]
    for prompt, _ in model.calls:
        assert "acorn" not in prompt and "coconut" not in prompt
        assert "Candidate text" not in prompt


@pytest.mark.parametrize(
    "method", ["_score_cogvlm_options_binary", "_score_llava_options_binary"]
)
def test_historic_models_hide_filenames(method):
    model = HistoricLocalVLMModel(model_name="recording", device="cpu")
    prompts = []
    model._score_yes_no_from_logits = lambda prompt, images: prompts.append(prompt) or 0.0
    getattr(model, method)(_trial(option_image_paths=["acorn.webp", "coconut.webp"]))
    assert len(prompts) == 2
    for prompt in prompts:
        assert "acorn" not in prompt and "coconut" not in prompt
        assert "Candidate text" not in prompt


def test_text_options_are_shown(monkeypatch):
    monkeypatch.setenv("FORCE_BINARY_LABEL_SCORING", "1")
    model = RecordingModel()
    model.evaluate_trial(_trial())
    assert "Candidate text: acorn\n" in model.calls[0][0]
    assert "Candidate text: coconut\n" in model.calls[1][0]
