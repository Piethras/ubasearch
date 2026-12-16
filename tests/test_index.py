import pytest

from ubasearch.index import InvertedIndex


def make_index() -> InvertedIndex:
    index = InvertedIndex()
    index.add_document(1, ["boundary", "layer", "flow", "layer"])
    index.add_document(2, ["flow", "layer"])
    index.add_document(3, [])          # an empty record, like 471 and 995
    return index


def test_postings_hold_positions():
    index = make_index()
    assert index.postings["layer"] == {1: [1, 3], 2: [1]}
    assert index.postings["boundary"] == {1: [0]}


def test_tf_df_and_doc_ids():
    index = make_index()
    assert index.tf("layer", 1) == 2
    assert index.tf("layer", 3) == 0
    assert index.df("layer") == 2
    assert index.doc_ids("flow") == [1, 2]


def test_unknown_term():
    index = make_index()
    assert index.df("zzz") == 0
    assert index.doc_ids("zzz") == []


def test_lengths_and_empty_record_is_kept():
    index = make_index()
    assert index.doc_len == {1: 4, 2: 2, 3: 0}
    assert index.num_docs == 3
    assert index.avg_doc_len == 2.0


def test_stats():
    stats = make_index().stats()
    assert stats["vocabulary"] == 3
    assert stats["postings"] == 5
    assert stats["tokens"] == 6
    assert stats["top_term"] == "layer"


@pytest.mark.parametrize("name", ["index.pkl", "index.json"])
def test_save_and_reload_gives_the_same_index(tmp_path, name):
    index = make_index()
    index.save(tmp_path / name)
    loaded = InvertedIndex.load(tmp_path / name)
    assert loaded.postings == index.postings
    assert loaded.doc_len == index.doc_len
    assert loaded.postings["layer"][1] == [1, 3]   # integer keys, no KeyError