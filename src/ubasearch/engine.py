from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from .boolean import BooleanSearcher, QueryError
from .cranfield import load_documents
from .improve import RocchioRanker
from .index import InvertedIndex, build_index
from .ranking import BM25Ranker, Ranker, TfIdfRanker
from .snippet import make_snippet
from .textproc import TextProcessor

MODELS = ("rocchio", "bm25", "tfidf")
_OPERATORS = {"AND", "OR", "NOT"}


class SearchError(Exception):
    """A problem with the user's query; the message is meant to be shown."""


@dataclass
class Result:
    doc_id: int
    score: float | None      # None for Boolean results (they are not ranked)
    title: str
    snippet: str


@dataclass
class Response:
    results: list[Result]    # the top k
    total: int               # how many documents match in all


class SearchEngine:
    def __init__(
        self,
        docs: list[dict],
        index: InvertedIndex,
        processor: TextProcessor,
        mark: tuple[str, str] = ("*", "*"),
    ) -> None:
        self.docs = {doc["id"]: doc for doc in docs}
        self.index = index
        self.processor = processor
        self.mark = mark
        self._boolean = BooleanSearcher(index, processor)
        self._rankers: dict[str, Ranker] = {}

    @classmethod
    def from_files(
        cls,
        data_dir: str | Path = "data",
        index_path: str | Path = "index/stemmed.pkl",
        **kwargs,
    ) -> "SearchEngine":
        data_dir, index_path = Path(data_dir), Path(index_path)
        docs = load_documents(data_dir / "cran.all.1400")
        processor = TextProcessor(
            stem=True, remove_stopwords=True,
            stopwords_path=data_dir / "english_stopwords.txt",
        )
        if index_path.exists():
            index = InvertedIndex.load(index_path)
        else:
            index = build_index(docs, processor)
            index.save(index_path)
        return cls(docs, index, processor, **kwargs)

    def _ranker(self, model: str) -> Ranker:
        if model not in self._rankers:
            if model == "bm25":
                self._rankers[model] = BM25Ranker(self.index)
            elif model == "tfidf":
                self._rankers[model] = TfIdfRanker(self.index)
            elif model == "rocchio":
                self._rankers[model] = RocchioRanker(self.index, base=self._ranker("bm25"))
            else:
                raise SearchError(f"Unknown model '{model}'. Choose from: {', '.join(MODELS)}.")
        return self._rankers[model]

    def ranked(self, query: str, model: str = "rocchio", k: int = 10) -> Response:
        query = query.strip()
        if not query:
            raise SearchError("Please type a query.")
        terms = self.processor.process(query)
        if not terms:
            raise SearchError("Your query contains only stop words. Try other words.")
        scores = self._ranker(model).score(terms)
        matching = sorted((d for d, s in scores.items() if s > 0), key=lambda d: (-scores[d], d))
        return Response([self._result(d, scores[d], terms) for d in matching[:k]], len(matching))

    def boolean(self, query: str, k: int = 10) -> Response:
        query = query.strip()
        if not query:
            raise SearchError("Please type a query.")
        try:
            doc_ids = self._boolean.search(query)
        except QueryError as error:
            raise SearchError(str(error)) from None
        words = [w for w in re.findall(r'[^\s()"]+', query) if w not in _OPERATORS]
        terms = self.processor.process(" ".join(words))
        return Response([self._result(d, None, terms) for d in doc_ids[:k]], len(doc_ids))

    def _result(self, doc_id: int, score: float | None, terms: list[str]) -> Result:
        doc = self.docs[doc_id]
        text = doc.get("W") or doc.get("T") or ""
        return Result(
            doc_id,
            score,
            doc.get("T") or "(no title)",
            make_snippet(text, terms, self.processor, mark=self.mark),
        )