from unittest.mock import Mock

import pytest
import torch
from PIL import Image

from levante_bench.runtime.modeling import build_model, resolve_model_config


@pytest.mark.parametrize("size", ["3B", "8B", "14B"])
def test_ministral_checkpoint(size):
    config = resolve_model_config("ministral", {"size": size})
    model = build_model("ministral", config, "cpu", auto_load=False)
    assert model.model_name == f"mistralai/Ministral-3-{size}-Instruct-2512-BF16"
    assert not model.use_json_format


def test_ministral_interleaved_images_and_continuation(tmp_path):
    config = resolve_model_config("ministral")
    model = build_model("ministral", config, "cpu", auto_load=False)
    paths = [tmp_path / "context.png", tmp_path / "option.png"]
    for path, size in zip(paths, [(8, 4), (4, 8)]):
        Image.new("RGB", size).save(path)
    model.processor = Mock()
    model.processor.apply_chat_template.return_value = {
        "input_ids": [1, 2],
        "attention_mask": [1, 1],
        "pixel_values": [torch.ones(3, 4, 8), torch.ones(3, 8, 4)],
    }
    model.processor.decode.return_value = "A"
    model.model = Mock()
    model.model.generate.return_value = torch.tensor([[1, 2, 3]])
    assert model.generate("<image0> A: <image1>", paths, 10) == "A"
    messages = model.processor.apply_chat_template.call_args.args[0]
    content = messages[-1]["content"]
    assert [p["type"] for p in content] == ["image", "text", "image"]
    assert content[0]["base64"].startswith("data:image/png;base64,")
    inputs = model.model.generate.call_args.kwargs
    assert inputs["pixel_values"].shape == (2, 3, 8, 8)
    assert inputs["image_sizes"].tolist() == [[4, 8], [8, 4]]
    assert inputs["max_new_tokens"] == 10 and not inputs["do_sample"]
    model.processor.decode.assert_called_once_with([3], skip_special_tokens=True)


def test_ministral_score_choices_uses_padded_images(tmp_path):
    config = resolve_model_config("ministral")
    model = build_model("ministral", config, "cpu", auto_load=False)
    paths = [tmp_path / "context.png", tmp_path / "option.png"]
    for path, size in zip(paths, [(8, 4), (4, 8)]):
        Image.new("RGB", size).save(path)
    model.processor = Mock()
    model.processor.apply_chat_template.return_value = {
        "input_ids": [1, 2],
        "attention_mask": [1, 1],
        "pixel_values": [torch.ones(3, 4, 8), torch.ones(3, 8, 4)],
    }
    model.processor.encode.side_effect = lambda text, add_special_tokens=False: {
        " yes": [11],
        " no": [12],
    }[text]
    model.model = Mock()
    logits = torch.zeros(1, 2, 16)
    logits[0, -1, 11] = 2.0
    logits[0, -1, 12] = -1.0
    model.model.return_value = Mock(logits=logits)
    scores = model.score_choices("<image0> A: <image1>", paths, (" yes", " no"))
    assert scores["choice_token_ids"] == [11, 12]
    assert scores["choice_logits"] == [2.0, -1.0]
    inputs = model.model.call_args.kwargs
    assert inputs["pixel_values"].shape == (2, 3, 8, 8)
