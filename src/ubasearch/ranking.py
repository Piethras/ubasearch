"""Ranked retrieval: tf-idf with cosine similarity, and BM25 (our own code)."""

from __future__ import annotations

import math
from collections import Counter, defaultdict

from .index import InvertedIndex


class Ranker:
    """Base class: subclasses implement score(terms) -> {doc_id: score}."""

    def __init__(self, index: InvertedIndex) -> None:
        self.index = index

    def score(self, terms: list[str]) -> dict[int, float]:
        raise NotImplementedError

    def rank(self, terms: list[str]) -> list[int]:
        """All documents, best first; ties (and unscored documents) by number."""
        scores = self.score(terms)
        return sorted(self.index.doc_len, key=lambda d: (-scores.get(d, 0.0), d))

    def search(self, terms: list[str], k: int = 10) -> list[tuple[int, float]]:
        """The top k documents with their scores."""
        scores = self.score(terms)
        return [(d, scores.get(d, 0.0)) for d in self.rank(terms)[:k]]


class TfIdfRanker(Ranker):
    """Weight (1 + log10 tf) * log10(N / df) in documents and query, cosine."""

    def __init__(self, index: InvertedIndex) -> None:
        super().__init__(index)
        n = index.num_docs
        self.idf = {t: math.log10(n / len(docs)) for t, docs in index.postings.items()}
        squares: dict[int, float] = defaultdict(float)
        for term, docs in index.postings.items():
            for doc, positions in docs.items():
                weight = (1 + math.log10(len(positions))) * self.idf[term]
                squares[doc] += weight * weight
        self.doc_norm = {doc: math.sqrt(total) for doc, total in squares.items()}

    def score(self, terms: list[str]) -> dict[int, float]:
        query_tf = Counter(t for t in terms if t in self.idf)
        weights = {t: (1 + math.log10(c)) * self.idf[t] for t, c in query_tf.items()}
        query_norm = math.sqrt(sum(w * w for w in weights.values()))
        if not query_norm:
            return {}
        scores: dict[int, float] = defaultdict(float)
        for term, query_weight in weights.items():
            for doc, positions in self.index.postings[term].items():
                doc_weight = (1 + math.log10(len(positions))) * self.idf[term]
                scores[doc] += query_weight * doc_weight
        return {
            doc: total / (self.doc_norm[doc] * query_norm)
            for doc, total in scores.items()
            if self.doc_norm[doc] > 0
        }


class BM25Ranker(Ranker):
    """Okapi BM25 with idf = ln((N - df + 0.5) / (df + 0.5)), floored at 0."""

    def __init__(
        self,
        index: InvertedIndex,
        k1: float = 1.2,
        b: float = 0.75,
        floor_idf: bool = True,
    ) -> None:
        super().__init__(index)
        self.k1, self.b = k1, b
        n = index.num_docs
        self.idf = {}
        for term, docs in index.postings.items():
            df = len(docs)
            idf = math.log((n - df + 0.5) / (df + 0.5))
            self.idf[term] = max(idf, 0.0) if floor_idf else idf

    def score(self, terms: list[str]) -> dict[int, float]:
        return self.score_weighted(Counter(terms))

    def score_weighted(self, weights: dict[str, float]) -> dict[int, float]:
        """BM25 with a weight per query term (a repeated term has weight 2, 3, ...)."""
        avg_len = self.index.avg_doc_len
        scores: dict[int, float] = defaultdict(float)
        for term, weight in weights.items():
            idf = self.idf.get(term)
            if not idf:                         # unknown term, or weight floored to 0
                continue
            for doc, positions in self.index.postings[term].items():
                tf = len(positions)
                norm = self.k1 * (1 - self.b + self.b * self.index.doc_len[doc] / avg_len)
                scores[doc] += weight * idf * tf * (self.k1 + 1) / (tf + norm)
        return dict(scores)