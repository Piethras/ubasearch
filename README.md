# UBaSearch: a mini search engine on the Cranfield collection

Information Retrieval mini project, NAHPI, The University of Bamenda, 2026/2027.
Author(s): `<names and matricule numbers>`

UBaSearch indexes the 1,400 Cranfield abstracts (title plus abstract) and answers
**ranked** queries (tf-idf with cosine, BM25, BM25 with Rocchio pseudo-relevance
feedback) and **Boolean** queries (AND, OR, NOT, brackets, quoted phrases). All the
retrieval code is our own; `rank_bm25` is used only in `check_library.py` to verify
our BM25.

## 1. Install

Python 3.9 or newer (developed on 3.12).

```
python -m venv .venv
.venv\Scripts\Activate.ps1          # Windows PowerShell
# source .venv/bin/activate         # macOS / Linux
pip install -r requirements.txt
pip install -e .
```

The Cranfield files are already in `data/` (`cran.all.1400`, `cran.qry`, `cranqrel`,
`english_stopwords.txt`), taken from the lecturer's project pack.

## 2. Build the index

```
python build_index.py
```

Builds the positional inverted index (stop words removed, Porter stemming), prints its
size and saves it to `index/stemmed.pkl`. Delete `index/` if you change the text
processing, so it is rebuilt.

## 3. Run queries

```
python app.py            # add --plain to mark matches with *stars* instead of colour
```

The saved index is loaded once at start-up. Type a query and press Enter.

| Command | Effect |
|---|---|
| `:ranked` | ranked search (default), top 10 with title, snippet and score |
| `:boolean` | Boolean search; matches are listed by document number |
| `:model rocchio\|bm25\|tfidf` | choose the ranking model (default: BM25 with Rocchio feedback) |
| `:help`, `:quit` | help, leave |

Boolean syntax: `AND`, `OR`, `NOT` in capitals; precedence NOT, then AND, then OR;
brackets override; two terms side by side mean AND; `"quoted phrases"` need the words
at consecutive positions. Examples:

```
flow past a flat plate
"boundary layer" AND NOT laminar
(supersonic OR hypersonic) AND "heat transfer"
```

Empty queries, stop-word-only queries, unknown words and malformed Boolean queries
(unbalanced quotes or brackets, dangling operators) give a message, never a traceback.

## 4. Reproduce the results

```
python run_experiments.py     # results table + results/per_query_ap.csv
python tune_feedback.py       # choose Rocchio settings on odd queries, report on even ones
python check_library.py       # cross-check our BM25 against the rank_bm25 library
pytest                        # all tests
```

Results on all 225 queries (title + abstract, stop words removed, BM25 k1 = 1.2, b = 0.75):

| Configuration | P@10 | MAP | nDCG@10 |
|---|---|---|---|
| tf-idf with cosine, no stemming | 0.204 | 0.254 | 0.310 |
| tf-idf with cosine, Porter stemming | 0.221 | 0.276 | 0.337 |
| BM25, no stemming | 0.231 | 0.291 | 0.356 |
| BM25, Porter stemming | 0.239 | 0.315 | 0.372 |
| BM25 + Rocchio feedback (k=10, m=10, w=0.5), Porter | 0.260 | 0.336 | 0.382 |

Index statistics (title + abstract):

| Configuration | Vocabulary | Postings | Tokens | Avg length |
|---|---|---|---|---|
| no stop-word removal, no stemming | 7,467 | 122,680 | 242,776 | 173.4 |
| stop words removed | 7,348 | 92,608 | 143,833 | 102.7 |
| stop words removed + Porter | 4,706 | 86,562 | 143,833 | 102.7 |

## 5. Design decisions

- **Fields:** title and abstract are indexed together (`.T` plus `.W`).
- **Documents 471 and 995** are empty in the collection. They are kept (length 0) so
  document numbers stay aligned with the judgments; the interface shows `(no title)`.
- **Positions** are counted after stop-word removal, starting at 0.
- **Query numbering:** `cranqrel` numbers the queries 1 to 225 in file order, not by
  the `.I` numbers in `cran.qry`; `load_queries` adds this number as `qid`.
- **BM25:** k1 = 1.2, b = 0.75; idf = ln((N - df + 0.5) / (df + 0.5)) floored at 0, so
  very common terms (df > N/2) never lower a score.
- **tf-idf:** weight (1 + log10 tf) x log10(N / df) for documents and queries, cosine.
- **Relevance for P@10 and MAP:** codes 1 to 4 count as relevant. nDCG@10 uses graded
  gains 4, 3, 2, 1 for codes 1 to 4. The code -1 is never relevant and has gain 0.
- **Rocchio feedback (gamma = 0):** top k = 10 documents are assumed relevant; the
  m = 10 strongest centroid terms not already in the query are added with weight 0.5.
  These settings were fixed in advance, not tuned on the 225 queries.
- One text pipeline (`TextProcessor`) is used for documents and queries alike.

## 6. Project layout

```
data/                  Cranfield files and stop-word list
src/ubasearch/
    cranfield.py       reading the documents, queries and judgments
    textproc.py        tokenising, stop words, Porter stemming
    index.py           positional inverted index, save and load
    boolean.py         AND / OR / NOT merges, phrase queries, query parser
    ranking.py         tf-idf with cosine, BM25
    metrics.py         P@10, average precision, nDCG@10
    improve.py         Rocchio pseudo-relevance feedback (M6)
    snippet.py         result snippets with highlighted query words
    engine.py          the search engine used by the interface
tests/                 pytest tests, including the lecturer's reference counts
app.py                 command-line interface
build_index.py         builds and saves the index
run_experiments.py     one command that prints the results table
tune_feedback.py       fair tuning of the feedback settings
check_library.py       checks our BM25 against rank_bm25
```

## 7. Acknowledgements

- The Cranfield 1400 collection comes from the University of Glasgow test collections
  page, via the lecturer's project pack (`<course/lecturer>`).
- The record-parsing approach, the query-numbering rule and the relevance constants in
  `cranfield.py`, and the definitions of the three measures in `metrics.py`, follow the
  lecturer's `starter.py`.
- An AI assistant (Claude, Anthropic) was used for guidance and code drafting, as the
  project brief allows. `<Every member can explain every part of the code.>`