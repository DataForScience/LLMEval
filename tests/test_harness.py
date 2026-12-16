"""Fast, offline tests for the harness itself. Run with: python -m pytest

No test calls a model. Tests that need replies read the recorded runs in runs/.
"""
import numpy as np
import pandas as pd
import pytest

from evalharness import gate, runner
from evalharness.data import load_split
from evalharness.runner import run_eval, run_key
from evalharness.scorers import exact, parse_answer, parse_grade, rubric, rubric_checks
from evalharness.stats import agreement, bootstrap_ci, compare, mcnemar_exact

GOOD = "REASON: Nine times 136 is 1,224.\nANSWER: B"

# A run that is recorded in runs/. The tests pin every ingredient, so they do
# not depend on the prompt or the settings a pull request is changing.
RECORDED = dict(prompt="prompts/mmlu_candidate.txt", model="anthropic/claude-haiku-5-5",
                max_tokens=4096, quiet=True)
THRESHOLDS = {"accuracy_floor": 0.70, "rubric_floor": 0.90, "level": 0.95}


class ModelWasCalled(Exception):
    pass


@pytest.fixture
def no_model(monkeypatch):
    """Fail loudly if anything tries to call a model."""
    def refuse(*args, **kwargs):
        raise ModelWasCalled()
    monkeypatch.setattr(runner, "inspect_eval", refuse)


def results(exact_scores, rubric_score=1.0):
    """A synthetic results table, shaped like the output of run_eval."""
    n = len(exact_scores)
    return pd.DataFrame({"id": [f"item-{i:03d}" for i in range(n)],
                         "exact": exact_scores, "rubric": [rubric_score] * n})


# ---------------------------------------------------------------- data
def test_splits_are_disjoint_and_valid():
    calibration, regression = load_split("calibration"), load_split("regression")
    assert not set(calibration["id"]) & set(regression["id"])
    assert len(calibration) == 100 and len(regression) == 300


# ---------------------------------------------------------------- scorers
@pytest.mark.parametrize("response, letter", [
    (GOOD, "B"),
    ("REASON: x\nANSWER: (C)", "C"),
    ("The answer is B", None),
    ("ANSWER: A\nANSWER: B", None),
    ("answer: b", None),
    ("", None),
    (None, None),
])
def test_parse_answer(response, letter):
    assert parse_answer(response) == letter


def test_exact_and_rubric():
    assert exact(GOOD, "B") == 1 and exact(GOOD, "C") == 0
    assert rubric(GOOD) == 1.0
    assert rubric("I think it is B.") == 0.0
    chatty = "Sure!\n" + GOOD
    assert rubric_checks(chatty)["nothing_else"] is False
    assert rubric_checks("REASON: " + "word " * 60 + "\nANSWER: A")["reason_is_short"] is False


def test_parse_grade():
    assert parse_grade("WHY: fine.\nGRADE: PASS") is True
    assert parse_grade("grade: fail") is False
    assert parse_grade("looks good to me") is None


# ---------------------------------------------------------------- statistics
def test_bootstrap_ci_brackets_the_mean():
    scores = np.array([1] * 80 + [0] * 20)
    mean, low, high = bootstrap_ci(scores)
    assert mean == 0.8 and low < 0.8 < high
    assert 0.70 < low < 0.75 and 0.85 < high < 0.90
    assert bootstrap_ci(scores) == bootstrap_ci(scores), "same seed, same interval"


def test_mcnemar_and_compare():
    a = np.array([1] * 50 + [0] * 50)
    b = a.copy()
    assert mcnemar_exact(a, b) == (0, 0, 1.0)
    b[50:65] = 1                       # b fixes 15 items and breaks none
    b_wins, a_wins, p = mcnemar_exact(a, b)
    assert (b_wins, a_wins) == (15, 0) and p < 0.001
    assert compare(a, b)["verdict"] == "B is better"
    assert compare(b, a)["verdict"] == "B is worse"
    assert compare(a, a)["verdict"] == "No detectable difference"


def test_agreement():
    stats = agreement([1, 1, 0, 0], [1, 1, 0, 1])
    assert stats["agreement"] == 0.75 and stats["false_pass"] == 1 and stats["false_fail"] == 0


# ---------------------------------------------------------------- recorded runs
def test_run_key_changes_with_every_ingredient():
    base = dict(kind="generate", model="provider/model", inputs=["question 1"], max_tokens=4096, run_id=0)
    keys = {run_key(**base)}
    for change in (dict(model="provider/other"), dict(inputs=["question 1 "]),
                   dict(max_tokens=512), dict(run_id=1)):
        keys.add(run_key(**{**base, **change}))
    assert len(keys) == 5
    assert run_key(**base) == run_key(**base)


def test_recorded_run_is_replayed_without_calling_the_model(no_model):
    first = run_eval(**RECORDED)
    again = run_eval(**RECORDED)
    assert len(first) == 300
    assert first["response"].tolist() == again["response"].tolist()
    assert set(first["exact"]) <= {0, 1}


def test_an_unrecorded_run_calls_the_model(no_model):
    with pytest.raises(ModelWasCalled):
        run_eval(**RECORDED, run_id=987654321)


def test_scores_are_recomputed_from_the_recorded_replies(no_model, monkeypatch):
    monkeypatch.setattr(runner, "rubric", lambda response: 0.0)
    frame = run_eval(**RECORDED)
    assert frame["rubric"].sum() == 0, "a scorer change must take effect without a model call"


# ---------------------------------------------------------------- gate
def test_gate_passes_the_baseline_and_blocks_what_is_worse():
    baseline = results([1] * 90 + [0] * 10)
    assert gate.check(baseline, baseline, THRESHOLDS)["passed"]

    broken = results([0] * 100, rubric_score=0.0)
    result = gate.check(broken, baseline, THRESHOLDS)
    assert [c["passed"] for c in result["checks"]] == [False, False, False]
    assert "FAIL" in gate.report(result)

    worse = results([1] * 80 + [0] * 20)           # ten items broken, format intact
    failed = [c["name"] for c in gate.check(worse, baseline, THRESHOLDS)["checks"] if not c["passed"]]
    assert failed == ["no_regression"], "clears both floors, still worse than the baseline"
