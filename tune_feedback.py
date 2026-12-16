"""Choose Rocchio settings on odd-numbered queries, report on even-numbered ones."""

import itertools

from ubasearch.cranfield import load_documents, load_qrels, load_queries
from ubasearch.improve import RocchioRanker
from ubasearch.index import build_index
from ubasearch.metrics import evaluate
from ubasearch.ranking import BM25Ranker
from ubasearch.textproc import TextProcessor

docs = load_documents("data/cran.all.1400")
queries = load_queries("data/cran.qry")
qrels = load_qrels("data/cranqrel")
processor = TextProcessor(stem=True)
index = build_index(docs, processor)
base = BM25Ranker(index)

odd = [q for q in queries if q["qid"] % 2 == 1]
even = [q for q in queries if q["qid"] % 2 == 0]

best = max(
    (evaluate(RocchioRanker(index, k, m, w, base), processor, odd, qrels)["MAP"], k, m, w)
    for k, m, w in itertools.product((5, 10, 15), (5, 10, 20), (0.25, 0.5, 1.0))
)
print(f"best on odd queries: MAP {best[0]:.4f} with k={best[1]}, m={best[2]}, w={best[3]}")
_, k, m, w = best
print(f"even queries, BM25 baseline        : MAP {evaluate(base, processor, even, qrels)['MAP']:.4f}")
print(f"even queries, Rocchio (tuned)      : MAP {evaluate(RocchioRanker(index, k, m, w, base), processor, even, qrels)['MAP']:.4f}")
print(f"even queries, Rocchio (10, 10, 0.5): MAP {evaluate(RocchioRanker(index, 10, 10, 0.5, base), processor, even, qrels)['MAP']:.4f}")