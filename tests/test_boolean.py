from pathlib import Path

import pytest

from ubasearch.boolean import (
    BooleanSearcher,
    QueryError,
    and_not,
    intersect,
    union,
)
from ubasearch.cranfield import load_documents
from ubasearch.index import InvertedIndex, build_index
from ubasearch.textproc import TextProcessor



def test_intersect():
    assert intersect([1, 3, 5, 7], [3, 4, 5, 8]) == [3, 5]
    assert intersect([], [1, 2]) == []


def test_union():
    assert union([1, 3, 5], [2, 3, 6]) == [1, 2, 3, 5, 6]
    assert union([], [4]) == [4]


def test_and_not():
    assert and_not([1, 2, 3, 4, 5], [2, 4, 9]) == [1, 3, 5]
    assert and_not([1, 2], []) == [1, 2]




def tiny_searcher() -> BooleanSearcher:
    processor = TextProcessor(stem=False, remove_stopwords=False)
    index = InvertedIndex()
    index.add_document(1, processor.process("boundary layer flow"))
    index.add_document(2, processor.process("layer boundary"))
    index.add_document(3, processor.process("laminar boundary layer"))
    index.add_document(4, processor.process("shock wave"))
    index.add_document(5, [])                       # an empty record
    return BooleanSearcher(index, processor)


def test_terms_and_operators():
    s = tiny_searcher()
    assert s.search("boundary") == [1, 2, 3]
    assert s.search("boundary AND flow") == [1]
    assert s.search("flow OR shock") == [1, 4]
    assert s.search("boundary AND NOT laminar") == [1, 2]
    assert s.search("NOT boundary") == [4, 5]       # the empty record is a document


def test_phrase_needs_consecutive_positions():
    s = tiny_searcher()
    assert s.search('"boundary layer"') == [1, 3]   # document 2 has them reversed
    assert s.search('"layer boundary"') == [2]
    assert s.search('"boundary layer" AND NOT laminar') == [1]


def test_precedence_and_brackets():
    s = tiny_searcher()
    # AND binds tighter than OR
    assert s.search("shock OR flow AND layer") == [1, 4]
    assert s.search("(shock OR flow) AND layer") == [1]


def test_adjacent_terms_mean_and():
    assert tiny_searcher().search("boundary layer") == tiny_searcher().search(
        "boundary AND layer"
    )


def test_unknown_word_gives_no_documents():
    assert tiny_searcher().search("zzz") == []


@pytest.mark.parametrize(
    "bad", ["", "   ", '"unclosed', "a AND", "AND a", "(a OR b", "a OR OR b", ")"]
)
def test_malformed_queries_raise_query_error(bad):
    with pytest.raises(QueryError):
        tiny_searcher().search(bad)




DATA = Path("data/cran.all.1400")

TABLE_G3 = {
    "boundary": 458,
    "layer": 397,
    "boundary AND layer": 358,
    "boundary OR layer": 497,
    "boundary AND NOT layer": 100,
    '"heat transfer"': 180,
    "heat AND transfer": 183,
    "supersonic OR hypersonic": 408,
    "NOT flow": 698,
    '"boundary layer"': 352,
    '"mach number"': 300,
    '"boundary layer" AND NOT laminar': 173,
}


@pytest.mark.skipif(not DATA.exists(), reason="Cranfield data not in data/")
def test_table_g3_counts_and_first_documents():
    processor = TextProcessor(stem=False, remove_stopwords=False)
    searcher = BooleanSearcher(build_index(load_documents(DATA), processor), processor)
    for query, expected in TABLE_G3.items():
        assert len(searcher.search(query)) == expected, query
    assert searcher.search('"heat transfer"')[:5] == [12, 21, 22, 23, 24]