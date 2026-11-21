"""Tests for scoring models on the children's IRT scale."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_PATH = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "analysis"
    / "estimate_model_irt_ability.py"
)


def _load_module():
    spec = importlib.util.spec_from_file_location("estimate_model_irt_ability", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _params(n_items: int = 80) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "difficulty": np.linspace(-3.0, 3.0, n_items),
            "discrimination": 1.0,
            "guessing": 0.25,
        }
    )


def test_canonical_uid_aligns_result_and_irt_ids() -> None:
    module = _load_module()
    assert module.canonical_uid("vocab__acorn") == module.canonical_uid("vocab_word_acorn")
    assert module.canonical_uid("tom_story1_reality_known_false_belief") == (
        "tom_reality_known_false_belief"
    )
    assert module.canonical_uid("trog_verb_eating") == "trog_verb_eating"


def test_score_respondent_recovers_ability_and_accepts_child_like_pattern() -> None:
    module = _load_module()
    params = _params()
    rng = np.random.default_rng(1)
    true_theta = 0.5
    # Expected response propensities of a respondent the IRT model describes exactly.
    k = module.item_probs(params, np.array([true_theta]))[0]

    fit = module.score_respondent(k, params, rng, n_sim=500)

    assert abs(fit["theta"] - true_theta) < 0.05
    assert fit["fit_p"] > module.MISFIT_P


def test_score_respondent_flags_reversed_difficulty_pattern() -> None:
    module = _load_module()
    params = _params()
    rng = np.random.default_rng(1)
    # Correct on the items hardest for children, wrong on the easiest ones.
    k = (params["difficulty"].to_numpy() < 0).astype(float)

    fit = module.score_respondent(k, params, rng, n_sim=500)

    assert fit["fit_p"] < module.MISFIT_P
    assert fit["fit_z"] < -2


def test_age_equivalent_is_withheld_for_misfit_and_out_of_range() -> None:
    module = _load_module()
    curve = pd.DataFrame({"ability": [-1.0, 0.0, 1.0], "age": [6.0, 8.0, 10.0]})

    assert module.age_equivalent(0.5, True, curve) == (9.0, "in_range")
    assert module.age_equivalent(0.5, False, curve) == (None, "misfit")
    assert module.age_equivalent(-2.0, True, curve) == (None, "below_youngest_bin")
    assert module.age_equivalent(2.0, True, curve) == (None, "above_oldest_bin")
