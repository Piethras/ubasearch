import time

from src.ubasearch.cranfield import load_documents
from src.ubasearch.index import build_index
from src.ubasearch.textproc import TextProcessor

start = time.perf_counter()
docs = load_documents("data/cran.all.1400")
processor = TextProcessor(stem=True, stopwords_path="data/english_stopwords.txt")
index = build_index(docs, processor)
index.save("index/stemmed.pkl")
stats = index.stats()
print(f"Indexed {index.num_docs} documents in {time.perf_counter() - start:.1f} s: "
      f"{stats['vocabulary']:,} terms, {stats['postings']:,} postings, "
      f"average length {stats['avg_length']:.1f}.")
print("Saved to index/stemmed.pkl")