import math

import pytest

from ubasearch.metrics import average_precision, ndcg_at_k, precision_at_k


def test_precision_at_k():
    assert precision_at_k([1, 2, 3], {1, 3}, k=2) == 0.5


def test_average_precision():
    assert average_precision([1, 2, 3], {1, 3}) == pytest.approx((1 + 2 / 3) / 2)


def test_ndcg_of_the_ideal_ranking_is_one():
    assert ndcg_at_k([1, 3, 2], {1: 1, 3: 3}) == pytest.approx(1.0)


def test_ndcg_matches_hand_calculation():
    # gains: code 1 -> 4, code 3 -> 2
    dcg = 4 / math.log2(2) + 0 + 2 / math.log2(4)
    ideal = 4 / math.log2(2) + 2 / math.log2(3)
    assert ndcg_at_k([1, 2, 3], {1: 1, 3: 3}) == pytest.approx(dcg / ideal)


def test_code_minus_one_gives_no_gain():
    assert ndcg_at_k([1, 2], {1: -1}) == 0.0