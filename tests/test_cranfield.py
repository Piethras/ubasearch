from ubasearch.cranfield import (
    doc_text,
    load_queries,
    parse_cranfield,
    parse_qrels,
    relevant_set,
)

DOCS = """.I 1
.T
a wing in a slipstream
.A
brenckman,m.
.W
an experimental study
of a wing.
.I 2
.T
simple shear flow
.W
viscous flow.
"""

# Like documents 471 and 995 in the real collection: every field is empty.
EMPTY_RECORD = """.I 3
.T
.A
.B
.W
"""

QUERIES = """.I 001
.W
first query
.I 004
.W
second query
"""


def test_parse_documents():
    docs = parse_cranfield(DOCS)
    assert len(docs) == 2
    assert docs[0]["id"] == 1
    assert docs[0]["T"] == "a wing in a slipstream"
    assert docs[0]["W"] == "an experimental study of a wing."
    assert "A" not in docs[1]


def test_query_ids_are_not_consecutive():
    queries = parse_cranfield(QUERIES)
    assert [q["id"] for q in queries] == [1, 4]


def test_empty_record_is_kept():
    docs = parse_cranfield(DOCS + EMPTY_RECORD)
    assert len(docs) == 3
    assert docs[2]["id"] == 3
    assert docs[2]["T"] == ""
    assert docs[2]["W"] == ""


def test_doc_text_joins_title_and_abstract():
    docs = parse_cranfield(DOCS)
    assert doc_text(docs[0]) == "a wing in a slipstream an experimental study of a wing."


def test_doc_text_of_empty_record_is_empty():
    docs = parse_cranfield(EMPTY_RECORD)
    assert doc_text(docs[0]) == ""


def test_load_queries_numbers_by_position(tmp_path):
    path = tmp_path / "cran.qry"
    path.write_text(QUERIES, encoding="utf-8")
    queries = load_queries(path)
    assert [q["id"] for q in queries] == [1, 4]    # the .I numbers skip
    assert [q["qid"] for q in queries] == [1, 2]   # the number cranqrel uses


def test_parse_qrels_keeps_codes():
    qrels = parse_qrels("1 5 1\n1 6 4\n1 7 -1\n2 8 3\n")
    assert qrels[1] == {5: 1, 6: 4, 7: -1}
    assert qrels[2] == {8: 3}


def test_relevant_set_counts_codes_1_to_4_and_ignores_minus_one():
    judgments = {5: 1, 6: 4, 7: -1}
    assert relevant_set(judgments) == {5, 6}


def test_relevant_set_with_a_stricter_cutoff():
    judgments = {5: 1, 6: 4, 7: -1}
    assert relevant_set(judgments, codes=(1, 2, 3)) == {5}