"""Positional inverted index: build, statistics, save and load."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

from .cranfield import doc_text
from .textproc import TextProcessor


class InvertedIndex:
    """term -> {doc_id: [positions]}, plus the length of every document.

    Positions count processed terms (after stop-word removal), from 0.
    """

    def __init__(self) -> None:
        self.postings: dict[str, dict[int, list[int]]] = {}
        self.doc_len: dict[int, int] = {}

    # ---- building ----

    def add_document(self, doc_id: int, terms: list[str]) -> None:
        self.doc_len[doc_id] = len(terms)
        for position, term in enumerate(terms):
            self.postings.setdefault(term, {}).setdefault(doc_id, []).append(position)

    # ---- collection statistics (needed by tf-idf and BM25) ----

    @property
    def num_docs(self) -> int:
        return len(self.doc_len)

    @property
    def avg_doc_len(self) -> float:
        return sum(self.doc_len.values()) / len(self.doc_len) if self.doc_len else 0.0

    def df(self, term: str) -> int:
        """Document frequency: number of documents containing the term."""
        return len(self.postings.get(term, {}))

    def tf(self, term: str, doc_id: int) -> int:
        """Term frequency of the term in one document."""
        return len(self.postings.get(term, {}).get(doc_id, ()))

    def doc_ids(self, term: str) -> list[int]:
        """Sorted document numbers containing the term (for Boolean merges)."""
        return sorted(self.postings.get(term, {}))

    def stats(self) -> dict:
        top_term, top_df = max(
            ((t, len(docs)) for t, docs in self.postings.items()),
            key=lambda pair: pair[1],
            default=("", 0),
        )
        return {
            "vocabulary": len(self.postings),
            "postings": sum(len(docs) for docs in self.postings.values()),
            "tokens": sum(self.doc_len.values()),
            "avg_length": self.avg_doc_len,
            "top_term": top_term,
            "top_df": top_df,
        }

    # ---- saving and loading ----

    def save(self, path: str | Path) -> None:
        """Save as JSON (if the name ends in .json) or as pickle (otherwise)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {"postings": self.postings, "doc_len": self.doc_len}
        if path.suffix == ".json":
            path.write_text(json.dumps(data), encoding="utf-8")
        else:
            with path.open("wb") as file:
                pickle.dump(data, file, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: str | Path) -> "InvertedIndex":
        path = Path(path)
        index = cls()
        if path.suffix == ".json":
            data = json.loads(path.read_text(encoding="utf-8"))
            # JSON turns the integer document numbers into strings: convert back.
            index.postings = {
                term: {int(doc): positions for doc, positions in docs.items()}
                for term, docs in data["postings"].items()
            }
            index.doc_len = {int(doc): n for doc, n in data["doc_len"].items()}
        else:
            with path.open("rb") as file:
                data = pickle.load(file)
            index.postings = data["postings"]
            index.doc_len = data["doc_len"]
        return index


def build_index(docs: list[dict], processor: TextProcessor) -> InvertedIndex:
    """Index title plus abstract of every record, empty records included."""
    index = InvertedIndex()
    for doc in docs:
        index.add_document(doc["id"], processor.process(doc_text(doc)))
    return index