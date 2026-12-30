"""A pair-matching run that is stopped and resumed matches an uninterrupted one."""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "analysis"))
import sds_pairs  # noqa: E402

BOARDS = [("a", "b", "c"), ("d", "e", "f", "g"), ("h", "i", "j"), ("k", "l", "m", "n")]


class FakeModel:
    def __init__(self, stop_after=None):
        self.calls = 0
        self.stop_after = stop_after

    def generate_chat(self, turns, max_new_tokens):
        if self.calls == self.stop_after:
            raise KeyboardInterrupt
        self.calls += 1
        # One unreadable answer in each chat, to check that blanks survive the CSV.
        return "no idea" if len(turns) == 3 else '{"cards": ["A", "B"]}'

    def parse_response(self, text):
        return text


@pytest.fixture
def run(monkeypatch):
    def _run(out, model, seed=0, resume=True):
        monkeypatch.setattr("levante_bench.runtime.api.load_model", lambda *a, **k: model)
        monkeypatch.setattr("levante_bench.runtime.modeling.resolve_model_config", lambda *a, **k: {})
        monkeypatch.setattr(
            "levante_bench.tasks.image_index.build_image_index", lambda *a, **k: defaultdict(str)
        )
        monkeypatch.setattr(sds_pairs, "bank_boards", lambda version: BOARDS)
        sds_pairs.cmd_run(argparse.Namespace(
            model="fake", size="1B", version="v1", device="cpu", orders=2, max_boards=None,
            seed=seed, prompt="game", distinct=False, chat=True, chat_no_restate=True,
            thinking_budget=None, max_new_tokens=None, output=out, resume=resume,
        ))
        return model.calls

    return _run


def test_resumed_run_matches_uninterrupted_run(run, tmp_path):
    full, stopped = tmp_path / "full.csv", tmp_path / "stopped.csv"
    total = run(full, FakeModel())
    # Two boards take 2 orders x (2 + 3) steps; stop one answer into the third.
    first_two = 2 * sum(sds_pairs.STEPS[len(b)] for b in BOARDS[:2])
    with pytest.raises(KeyboardInterrupt):
        run(stopped, FakeModel(stop_after=first_two + 1))
    assert run(stopped, FakeModel()) == total - first_two
    assert stopped.read_bytes() == full.read_bytes()


def test_without_resume_starts_over(run, tmp_path):
    out = tmp_path / "out.csv"
    total = run(out, FakeModel())
    assert run(out, FakeModel(), resume=False) == total


def test_refuses_a_file_with_other_card_orders(run, tmp_path):
    out = tmp_path / "out.csv"
    run(out, FakeModel(), seed=0)
    with pytest.raises(SystemExit, match="different card orders"):
        run(out, FakeModel(), seed=1)
