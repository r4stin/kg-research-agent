# tests/test_retrieval_metrics.py
"""Tests for the retrieval metrics."""
from evaluation.retrieval_eval import all_facts_at_k, recall_at_k, reciprocal_rank

A, B, C, D, E = ("p", 1), ("p", 2), ("p", 3), ("q", 1), ("q", 2)


def test_single_fact_found_at_rank_3():
    ranked, gold = [A, B, C, D], [{C}]
    assert recall_at_k(ranked, gold, 1) == 0.0
    assert recall_at_k(ranked, gold, 3) == 1.0
    assert reciprocal_rank(ranked, gold) == 1 / 3


def test_fact_with_alternative_chunks_counts_once():
    assert recall_at_k([A, B, D], [{B, D}], 3) == 1.0


def test_two_facts_only_one_found():
    ranked, gold = [A, B, C], [{B}, {E}]
    assert recall_at_k(ranked, gold, 3) == 0.5
    assert all_facts_at_k(ranked, gold, 3) == 0.0
    assert reciprocal_rank(ranked, gold) == 1 / 2


def test_two_facts_both_found():
    assert all_facts_at_k([E, A, B], [{B}, {E}], 3) == 1.0


def test_nothing_found_is_zero():
    assert recall_at_k([A, B], [{E}], 2) == 0.0
    assert reciprocal_rank([A, B], [{E}]) == 0.0
