"""M6: pseudo-relevance feedback (Rocchio with gamma = 0) on top of BM25."""

from __future__ import annotations

import math
from collections import Counter, defaultdict

from .index import InvertedIndex
from .ranking import BM25Ranker, Ranker


class RocchioRanker(Ranker):
    """BM25, then feedback: assume the top k documents are relevant, take the
    centroid of their tf-idf vectors, add the m strongest terms that are not
    already in the query with weight w, and run BM25 again."""

    def __init__(
        self,
        index: InvertedIndex,
        k: int = 10,
        m: int = 10,
        w: float = 0.5,
        base: BM25Ranker | None = None,
    ) -> None:
        super().__init__(index)
        self.base = base or BM25Ranker(index)
        self.k, self.m, self.w = k, m, w
        n = index.num_docs
        # tf-idf vector of every document, built once: doc -> {term: weight}
        self.doc_vectors: dict[int, dict[str, float]] = defaultdict(dict)
        for term, docs in index.postings.items():
            idf = math.log10(n / len(docs))
            for doc, positions in docs.items():
                self.doc_vectors[doc][term] = (1 + math.log10(len(positions))) * idf

    def expansion_terms(self, terms: list[str], top_docs: list[int]) -> list[str]:
        """The m strongest centroid terms that are not already in the query."""
        centroid: dict[str, float] = defaultdict(float)
        for doc in top_docs:
            for term, weight in self.doc_vectors[doc].items():
                centroid[term] += weight / len(top_docs)
        in_query = set(terms)
        candidates = [(w, t) for t, w in centroid.items() if t not in in_query]
        candidates.sort(key=lambda pair: (-pair[0], pair[1]))   # ties: alphabetical
        return [t for _, t in candidates[: self.m]]

    def score(self, terms: list[str]) -> dict[int, float]:
        first = self.base.score(terms)
        if not first:                       # nothing matched: no feedback possible
            return {}
        top = sorted(first, key=lambda d: (-first[d], d))[: self.k]
        weights = Counter(terms)
        for term in self.expansion_terms(terms, top):
            weights[term] = self.w
        return self.base.score_weighted(weights)