from ubasearch.improve import RocchioRanker
from ubasearch.index import InvertedIndex
from ubasearch.ranking import BM25Ranker


def feedback_index() -> InvertedIndex:
    """Documents 1 and 2 match query "a" and share the term "x" with document 6."""
    index = InvertedIndex()
    corpus = {
        1: ["a", "x"], 2: ["a", "x"], 3: ["c"], 4: ["y"],
        5: ["p"], 6: ["x", "b"], 7: ["q"], 8: ["r"],
    }
    for doc_id, terms in corpus.items():
        index.add_document(doc_id, terms)
    return index


def test_expansion_terms_exclude_query_terms():
    ranker = RocchioRanker(feedback_index(), k=2, m=2, w=0.5)
    assert ranker.expansion_terms(["a"], [1, 2]) == ["x"]


def test_feedback_pulls_in_a_document_sharing_an_expansion_term():
    index = feedback_index()
    assert BM25Ranker(index).rank(["a"])[:3] == [1, 2, 3]            # ties by number
    assert RocchioRanker(index, k=2, m=1, w=0.5).rank(["a"])[:3] == [1, 2, 6]


def test_no_match_means_no_feedback():
    assert RocchioRanker(feedback_index()).score(["zzz"]) == {}