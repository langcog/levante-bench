"""TinyLLaVA score_choices reads chat-template next-token logits."""

import os
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from levante_bench.models.tinyllava import TinyLLaVAModel

# Helpers live on this module because score_choices loads them from the
# checkpoint class's module. The fake model class below is defined here.
DEFAULT_IMAGE_TOKEN = "<image>"
IMAGE_TOKEN_INDEX = -200
PROMPTS: list[str] = []
LOADED_IMAGES: list[str] = []


class _Conv:
    def __init__(self) -> None:
        self.roles = ("USER", "ASSISTANT")
        self.messages: list[list[str | None]] = []

    def copy(self) -> "_Conv":
        return _Conv()

    def append_message(self, role: str, message: str | None) -> None:
        self.messages.append([role, message])

    def get_prompt(self) -> str:
        user = self.messages[0][1]
        return f"USER: {user} ASSISTANT:"


conv_phi_v0 = _Conv()


def load_image(path: str) -> str:
    LOADED_IMAGES.append(path)
    return path


def process_images(image, image_processor, model_cfg) -> torch.Tensor:
    return torch.ones(1, 3, 2, 2)


def tokenizer_image_token(prompt, tokenizer, image_token_index, return_tensors=None):
    PROMPTS.append(prompt)
    ids = [2, image_token_index, 3]
    if return_tensors == "pt":
        return torch.tensor(ids, dtype=torch.long)
    return ids


class _Tokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        mapping = {" yes": [7], " no": [8], "1": [1], "2": [2]}
        if text not in mapping:
            return [4, 5]
        return list(mapping[text])


class _FakeTiny(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1))
        self.vision_tower = SimpleNamespace(_image_processor=object())
        self.config = object()

    @property
    def device(self) -> torch.device:
        return self.anchor.device

    def forward(self, input_ids=None, images=None, use_cache=None, return_dict=None):
        logits = torch.zeros(1, input_ids.shape[1], 10)
        prompt = PROMPTS[-1]
        if "Candidate label: B" in prompt:
            logits[0, -1, 7] = 4.0
            logits[0, -1, 8] = 0.5
        else:
            logits[0, -1, 7] = 0.5
            logits[0, -1, 8] = 3.0
        return SimpleNamespace(logits=logits)


def _model() -> TinyLLaVAModel:
    PROMPTS.clear()
    LOADED_IMAGES.clear()
    model = TinyLLaVAModel()
    model.model = _FakeTiny()
    model.tokenizer = _Tokenizer()
    return model


def test_score_choices_reads_last_token_logits() -> None:
    model = _model()
    scored = model.score_choices(
        prompt_text="Which picture matches?",
        image_paths=["option.png"],
        choice_texts=(" yes", " no"),
    )

    assert LOADED_IMAGES == [os.path.abspath("option.png")]
    assert PROMPTS == ["USER: <image>\nWhich picture matches? ASSISTANT:"]
    assert scored["choice_token_ids"] == [7, 8]
    assert scored["choice_logits"] == pytest.approx([0.5, 3.0])
    assert scored["choice_probs"][1] > scored["choice_probs"][0]
    assert scored["num_tokens_generated"] == 0


def test_score_choices_rejects_multi_token_choice() -> None:
    model = _model()
    with pytest.raises(ValueError, match="one token"):
        model.score_choices("q", ["option.png"], choice_texts=("hello", " no"))
    assert PROMPTS == []


def test_score_choices_uses_blank_image_when_none_given() -> None:
    model = _model()
    model.score_choices("text only", [], choice_texts=("1", "2"))
    assert LOADED_IMAGES[0].endswith("blank.png")
    assert os.path.exists(LOADED_IMAGES[0])


def test_forced_binary_picks_option_with_higher_yes_margin(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("FORCE_BINARY_LABEL_SCORING", "1")
    for name in ("ctx.png", "a.png", "b.png"):
        Image.new("RGB", (8, 8), color=(255, 0, 0)).save(tmp_path / name)

    model = _model()
    result = model.evaluate_trial(
        {
            "trial_id": "t1",
            "item_uid": "u1",
            "prompt": "Which is the cat?",
            "answer_format": "label",
            "option_labels": ["A", "B"],
            "options": ["dog", "cat"],
            "context_image_paths": [str(tmp_path / "ctx.png")],
            "option_image_paths": [str(tmp_path / "a.png"), str(tmp_path / "b.png")],
            "correct_label": "B",
        }
    )

    assert result["predicted_label"] == "B"
    assert result["is_correct"] is True
    assert result["parse_method"] == "choice_binary_logits_forced"
    assert len(PROMPTS) == 2
    assert all(prompt.startswith("USER: <image>\n") for prompt in PROMPTS)
    assert all(path.endswith("grid.png") for path in LOADED_IMAGES)
