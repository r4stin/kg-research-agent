# tests/test_agreement.py
"""Hand-checked examples for Cohen's kappa."""
import pytest

from evaluation.agreement import cohen_kappa


def test_perfect_agreement():
    assert cohen_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == 1.0


def test_textbook_example():
    # 50 items: both yes 20, both no 15, human yes / judge no 5, human no / judge yes 10
    human = ["y"] * 20 + ["n"] * 15 + ["y"] * 5 + ["n"] * 10
    judge = ["y"] * 20 + ["n"] * 15 + ["n"] * 5 + ["y"] * 10
    # observed 0.70; expected 0.5*0.6 + 0.5*0.4 = 0.50; kappa = 0.40
    assert cohen_kappa(human, judge) == pytest.approx(0.40)


def test_chance_level_agreement_is_zero():
    assert cohen_kappa(["y", "y", "n", "n"], ["y", "n", "y", "n"]) == pytest.approx(0.0)


def test_undefined_when_everything_is_one_label():
    assert cohen_kappa(["y", "y"], ["y", "y"]) is None
