import time
from pathlib import Path

from src.ubasearch.cranfield import load_documents
from src.ubasearch.index import InvertedIndex, build_index
from src.ubasearch.textproc import TextProcessor

docs = load_documents("data/cran.all.1400")

configs = [
    ("no stop words, no stemming", dict(stem=False, remove_stopwords=False)),
    ("stop words removed", dict(stem=False, remove_stopwords=True)),
    ("stop words removed + Porter", dict(stem=True, remove_stopwords=True)),
]

print(f"{'configuration':30} {'vocab':>7} {'postings':>9} {'tokens':>8} {'avg len':>8}  top df")
for name, settings in configs:
    index = build_index(docs, TextProcessor(**settings))
    s = index.stats()
    print(f"{name:30} {s['vocabulary']:>7,} {s['postings']:>9,} {s['tokens']:>8,} "
          f"{s['avg_length']:>8.1f}  {s['top_term']} ({s['top_df']})")

# Save and reload the stemmed index in both formats; time and size them.
print()
for suffix in ("pkl", "json"):
    path = Path("index") / f"ubasearch.{suffix}"
    start = time.perf_counter()
    index.save(path)
    save_time = time.perf_counter() - start
    start = time.perf_counter()
    loaded = InvertedIndex.load(path)
    load_time = time.perf_counter() - start
    same = loaded.postings == index.postings and loaded.doc_len == index.doc_len
    print(f"{suffix:5} {path.stat().st_size / 1e6:.2f} MB  save {save_time:.2f}s  "
          f"load {load_time:.2f}s  identical after reload: {same}")