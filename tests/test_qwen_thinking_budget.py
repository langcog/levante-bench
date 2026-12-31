"""The Qwen thinking budget must see the end of thinking and keep the images."""

from types import SimpleNamespace

import torch

from levante_bench.models.qwen35 import Qwen35Model

THINK_END, EOS = 90, 99
SUFFIX = [80, THINK_END]
PROMPT = torch.tensor([[1, 2, 3]])


def _run(passes: list[list[int]], budget: int = 4):
    """Run the budget code on a fake model that emits `passes` in turn."""
    calls: list[dict] = []

    def generate(**kwargs):
        calls.append(kwargs)
        new = torch.tensor([passes[len(calls) - 1]])
        return torch.cat([kwargs["input_ids"], new], dim=-1)

    model = Qwen35Model()
    model.model = SimpleNamespace(
        generate=generate, generation_config=SimpleNamespace(eos_token_id=[EOS, 98])
    )
    model.processor = SimpleNamespace(
        tokenizer=SimpleNamespace(
            eos_token_id=EOS,
            convert_tokens_to_ids=lambda token: THINK_END,
            encode=lambda *a, **k: torch.tensor([SUFFIX]),
        ),
        decode=lambda ids, **k: " ".join(str(i) for i in ids if i != EOS),
    )
    inputs = {
        "input_ids": PROMPT,
        "attention_mask": torch.ones_like(PROMPT),
        "mm_token_type_ids": torch.tensor([[0, 1, 0]]),
        "pixel_values": torch.ones(4, 8),
        "image_grid_thw": torch.tensor([[1, 2, 2], [1, 2, 2]]),
    }
    text = model._generate_with_budget(inputs, PROMPT.shape[1], budget, 12)
    return text, calls, model.last_usage["thoughtsTokenCount"]


def test_finished_thinking_is_not_asked_again() -> None:
    text, calls, thought = _run([[10, THINK_END, 20, EOS]])
    assert (text, len(calls), thought) == ("20", 1, 1)


def test_cut_off_thinking_keeps_the_images() -> None:
    text, calls, thought = _run([[10, 11, 12, 13], [20, EOS]])
    assert (text, len(calls), thought) == ("20", 2, 4)
    second = calls[1]
    assert second["input_ids"].tolist() == [[1, 2, 3, 10, 11, 12, 13, *SUFFIX]]
    assert second["pixel_values"].shape == (4, 8)
    assert second["image_grid_thw"].shape == (2, 3)
    assert second["mm_token_type_ids"].tolist() == [[0, 1, 0, 0, 0, 0, 0, 0, 0]]
    assert second["attention_mask"].shape == second["input_ids"].shape


def test_answer_cut_off_after_thinking_continues_without_the_suffix() -> None:
    text, calls, thought = _run([[10, THINK_END, 20, 21], [22, EOS]])
    assert (text, len(calls), thought) == ("20 21 22", 2, 1)
    assert calls[1]["input_ids"].tolist() == [[1, 2, 3, 10, THINK_END, 20, 21]]


def test_answer_without_thinking_is_returned_as_is() -> None:
    text, calls, _ = _run([[20, 21, EOS]])
    assert (text, len(calls)) == ("20 21", 1)


def test_batched_eval_applies_the_thinking_budget() -> None:
    model = Qwen35Model()
    model.thinking_budget = 4
    seen: list[dict] = []
    model.evaluate_trial = lambda trial: seen.append(trial) or {"trial": trial}
    model.model = SimpleNamespace(
        generate=lambda **kwargs: (_ for _ in ()).throw(
            AssertionError("batched generate must not skip the thinking budget")
        )
    )
    trials = [{"trial_id": "a"}, {"trial_id": "b"}]
    assert model.evaluate_trials_batch(trials) == [{"trial": trials[0]}, {"trial": trials[1]}]
    assert seen == trials
