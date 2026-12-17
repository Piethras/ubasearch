from rank_bm25 import BM25Okapi

from src.ubasearch.cranfield import doc_text, load_documents, load_qrels, load_queries
from src.ubasearch.metrics import evaluate
from src.ubasearch.textproc import TextProcessor

docs = load_documents("data/cran.all.1400")
queries = load_queries("data/cran.qry")
qrels = load_qrels("data/cranqrel")


class LibraryRanker:
    def __init__(self, token_lists, doc_ids):
        self.bm25 = BM25Okapi(token_lists, k1=1.2, b=0.75)
        self.doc_ids = doc_ids

    def rank(self, terms):
        scores = self.bm25.get_scores(terms)
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], self.doc_ids[i]))
        return [self.doc_ids[i] for i in order]


for stem in (False, True):
    processor = TextProcessor(stem=stem)
    ranker = LibraryRanker([processor.process(doc_text(d)) for d in docs],
                           [d["id"] for d in docs])
    r = evaluate(ranker, processor, queries, qrels)
    print(f"library BM25, stem={stem}: MAP {r['MAP']:.3f}")   # about 0.289 and 0.314