"""Evaluation measures: P@10, average precision (MAP) and nDCG@10.

Written to be checked against starter.py's functions on the same ranking.
"""

from __future__ import annotations

import math

from .cranfield import GAIN, relevant_set


def precision_at_k(ranking: list[int], relevant: set[int], k: int = 10) -> float:
    return sum(1 for d in ranking[:k] if d in relevant) / k


def average_precision(ranking: list[int], relevant: set[int]) -> float:
    if not relevant:
        return 0.0
    hits, total = 0, 0.0
    for rank, doc in enumerate(ranking, start=1):
        if doc in relevant:
            hits += 1
            total += hits / rank
    return total / len(relevant)


def _dcg(gains: list[int]) -> float:
    return sum(g / math.log2(rank + 1) for rank, g in enumerate(gains, start=1))


def ndcg_at_k(ranking: list[int], judgments: dict[int, int], k: int = 10) -> float:
    """Graded nDCG. judgments is {doc_id: code}; code -1 (or unjudged) has gain 0."""
    gains = [GAIN.get(judgments.get(d, 0), 0) for d in ranking[:k]]
    ideal = sorted((GAIN.get(c, 0) for c in judgments.values()), reverse=True)[:k]
    best = _dcg(ideal)
    return _dcg(gains) / best if best else 0.0


def evaluate(ranker, processor, queries, qrels, k: int = 10) -> dict:
    """Run every query and average each measure over ALL queries (zeros included)."""
    p_scores, ap_scores, ndcg_scores = [], [], []
    for query in queries:
        judgments = qrels[query["qid"]]
        relevant = relevant_set(judgments)
        ranking = ranker.rank(processor.process(query["W"]))
        p_scores.append(precision_at_k(ranking, relevant, k))
        ap_scores.append(average_precision(ranking, relevant))
        ndcg_scores.append(ndcg_at_k(ranking, judgments, k))
    n = len(queries)
    return {
        "P@10": sum(p_scores) / n,
        "MAP": sum(ap_scores) / n,
        "nDCG@10": sum(ndcg_scores) / n,
        "ap_per_query": ap_scores,
    }