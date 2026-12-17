import pytest

from ubasearch.engine import MODELS, SearchEngine, SearchError
from ubasearch.index import build_index
from ubasearch.textproc import TextProcessor

DOCS = [
    {"id": 1, "T": "boundary layer theory", "W": "the boundary layer over a flat plate"},
    {"id": 2, "T": "supersonic flow", "W": "flow past a wedge at supersonic speed"},
    {"id": 3, "T": "heat transfer", "W": "heat transfer in a boundary layer"},
    {"id": 4, "T": "swept wing", "W": "lift of a swept wing"},
    {"id": 5, "T": "shock waves", "W": "normal shock wave in a nozzle"},
    {"id": 6, "T": "supersonic nozzle", "W": "design of a supersonic nozzle"},
    {"id": 7},                                   # empty record, like 471 and 995
    {"id": 8, "T": "rotor blades", "W": "rotor blade vibration"},
]


@pytest.fixture
def engine(tmp_path):
    stop_file = tmp_path / "stop.txt"
    stop_file.write_text("the of a in over at past to\n", encoding="utf-8")
    processor = TextProcessor(stem=True, remove_stopwords=True, stopwords_path=stop_file)
    return SearchEngine(DOCS, build_index(DOCS, processor), processor, mark=("<", ">"))


@pytest.mark.parametrize("model", MODELS)
def test_every_model_finds_the_matching_document_first(engine, model):
    response = engine.ranked("heat transfer", model)
    assert response.results[0].doc_id == 3
    assert response.total >= 1


def test_result_has_title_and_highlighted_snippet(engine):
    result = engine.ranked("heat transfer", "bm25").results[0]
    assert result.title == "heat transfer"
    assert "<heat>" in result.snippet
    assert result.score > 0


def test_ranked_returns_at_most_k_results(engine):
    assert len(engine.ranked("supersonic boundary layer", "bm25", k=2).results) == 2


def test_unknown_word_gives_no_results_not_an_error(engine):
    response = engine.ranked("zzzzqq", "bm25")
    assert response.results == [] and response.total == 0


@pytest.mark.parametrize("query", ["", "   "])
def test_empty_query_is_a_search_error(engine, query):
    with pytest.raises(SearchError):
        engine.ranked(query)
    with pytest.raises(SearchError):
        engine.boolean(query)


def test_stop_words_only_is_a_search_error(engine):
    with pytest.raises(SearchError, match="stop words"):
        engine.ranked("the of a")


def test_unknown_model_is_a_search_error(engine):
    with pytest.raises(SearchError):
        engine.ranked("heat", "magic")


def test_boolean_search_lists_matches_by_document_number(engine):
    response = engine.boolean('"boundary layer" AND NOT heat')
    assert [r.doc_id for r in response.results] == [1]
    assert response.results[0].score is None
    assert response.total == 1


def test_boolean_typo_gives_a_message_not_a_traceback(engine):
    with pytest.raises(SearchError, match="quotation"):
        engine.boolean('"boundary layer')
    with pytest.raises(SearchError):
        engine.boolean("boundary AND")


def test_record_without_title_shows_no_title(engine):
    response = engine.boolean("NOT boundary", k=10)
    empty = next(r for r in response.results if r.doc_id == 7)
    assert empty.title == "(no title)"
    assert empty.snippet == ""