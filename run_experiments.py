"""Rebuild every configuration and print the results table (M4 + M5)."""

import csv
from pathlib import Path

from ubasearch.cranfield import load_documents, load_qrels, load_queries
from ubasearch.index import build_index
from ubasearch.metrics import evaluate
from ubasearch.ranking import BM25Ranker, TfIdfRanker
from ubasearch.textproc import TextProcessor


def main() -> None:
    docs = load_documents("data/cran.all.1400")
    queries = load_queries("data/cran.qry")
    qrels = load_qrels("data/cranqrel")

    table, per_query = [], {}
    for stem in (False, True):
        processor = TextProcessor(stem=stem)
        index = build_index(docs, processor)
        rankers = (("tf-idf with cosine", TfIdfRanker(index)), ("BM25", BM25Ranker(index)))
        for name, ranker in rankers:
            label = f"{name}, {'Porter stemming' if stem else 'no stemming'}"
            result = evaluate(ranker, processor, queries, qrels)
            table.append((label, result))
            per_query[label] = result["ap_per_query"]

    print(f"{'configuration':38} {'P@10':>7} {'MAP':>7} {'nDCG@10':>8}")
    for label, r in table:
        print(f"{label:38} {r['P@10']:>7.3f} {r['MAP']:>7.3f} {r['nDCG@10']:>8.3f}")

    Path("results").mkdir(exist_ok=True)
    with open("results/per_query_ap.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["qid", *per_query])
        for i, query in enumerate(queries):
            writer.writerow([query["qid"], *(f"{per_query[l][i]:.4f}" for l in per_query)])


if __name__ == "__main__":
    main()