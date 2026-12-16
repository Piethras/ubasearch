"""Rebuild every configuration and print the results table (M4, M5, M6)."""

import csv
from pathlib import Path

from ubasearch.cranfield import load_documents, load_qrels, load_queries
from ubasearch.improve import RocchioRanker
from ubasearch.index import build_index
from ubasearch.metrics import evaluate
from ubasearch.ranking import BM25Ranker, TfIdfRanker
from ubasearch.textproc import TextProcessor

# Fixed before looking at any result (the guide's setting), not tuned on the queries.
FEEDBACK = dict(k=10, m=10, w=0.5)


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

    # M6: Rocchio feedback on the better configuration, BM25 with stemming
    processor = TextProcessor(stem=True)
    index = build_index(docs, processor)
    improved = evaluate(RocchioRanker(index, **FEEDBACK), processor, queries, qrels)
    label = "BM25 + Rocchio feedback, Porter stemming"
    table.append((label, improved))
    per_query[label] = improved["ap_per_query"]

    print(f"{'configuration':42} {'P@10':>7} {'MAP':>7} {'nDCG@10':>8}")
    for label, r in table:
        print(f"{label:42} {r['P@10']:>7.3f} {r['MAP']:>7.3f} {r['nDCG@10']:>8.3f}")

    baseline = per_query["BM25, Porter stemming"]
    better = sum(1 for new, old in zip(improved["ap_per_query"], baseline) if new > old + 1e-9)
    worse = sum(1 for new, old in zip(improved["ap_per_query"], baseline) if new < old - 1e-9)
    print(f"\nRocchio {FEEDBACK} vs BM25 (Porter): better on {better} queries, "
          f"worse on {worse}, unchanged on {len(queries) - better - worse}")

    Path("results").mkdir(exist_ok=True)
    with open("results/per_query_ap.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["qid", *per_query])
        for i, query in enumerate(queries):
            writer.writerow([query["qid"], *(f"{per_query[l][i]:.4f}" for l in per_query)])


if __name__ == "__main__":
    main()