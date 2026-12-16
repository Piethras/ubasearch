import math

import pytest

from ubasearch.index import InvertedIndex
from ubasearch.ranking import BM25Ranker, TfIdfRanker


def small_index() -> InvertedIndex:
    index = InvertedIndex()
    index.add_document(1, ["x", "y", "y"])
    index.add_document(2, ["y"])
    index.add_document(3, ["z"])
    return index


def test_bm25_score_matches_the_formula():
    scores = BM25Ranker(small_index()).score(["x"])
    idf = math.log((3 - 1 + 0.5) / (1 + 0.5))
    avg_len = 5 / 3
    expected = idf * 1 * 2.2 / (1 + 1.2 * (0.25 + 0.75 * 3 / avg_len))
    assert set(scores) == {1}
    assert scores[1] == pytest.approx(expected)


def test_unknown_terms_still_rank_every_document_by_number():
    ranker = BM25Ranker(small_index())
    assert ranker.rank(["nothing"]) == [1, 2, 3]


def test_bm25_negative_idf_is_floored_at_zero():
    # "y" is in 2 of 3 documents, so ln((3-2+0.5)/(2+0.5)) < 0
    assert BM25Ranker(small_index()).score(["y"]) == {}
    unfloored = BM25Ranker(small_index(), floor_idf=False).score(["y"])
    assert unfloored and all(v < 0 for v in unfloored.values())


def tfidf_index() -> InvertedIndex:
    index = InvertedIndex()
    index.add_document(1, ["a", "b"])
    index.add_document(2, ["a", "c"])
    index.add_document(3, ["c", "d"])
    return index


def test_tfidf_cosine_of_identical_vector_is_one():
    scores = TfIdfRanker(tfidf_index()).score(["a", "b"])
    assert scores[1] == pytest.approx(1.0)
    assert scores[2] < 1.0


def test_tfidf_ranks_matching_documents_first():
    assert TfIdfRanker(tfidf_index()).rank(["a", "b"]) == [1, 2, 3]