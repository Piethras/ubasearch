"""Text processing: tokenisation, lower-casing, stop-word removal, stemming."""

from __future__ import annotations

import re
from pathlib import Path

from nltk.stem import PorterStemmer

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def load_stopwords(path: str | Path) -> frozenset[str]:
    """Read a stop-word list, one or more words per line."""
    return frozenset(Path(path).read_text(encoding="utf-8").split())


class TextProcessor:
    """Turns raw text into a list of index terms.

    Documents and queries must go through the same TextProcessor settings,
    otherwise query terms never meet the indexed terms.
    """

    def __init__(
        self,
        stem: bool = True,
        remove_stopwords: bool = True,
        stopwords_path: str | Path = "data/english_stopwords.txt",
    ):
        self.stem = stem
        self.stopwords = (
            load_stopwords(stopwords_path) if remove_stopwords else frozenset()
        )
        self._stemmer = PorterStemmer()
        self._stem_cache: dict[str, str] = {}

    @staticmethod
    def tokenize(text: str) -> list[str]:
        """Lower-case the text and split it into alphanumeric tokens."""
        return _TOKEN_RE.findall(text.lower())

    def _stem_word(self, word: str) -> str:
        if word not in self._stem_cache:
            self._stem_cache[word] = self._stemmer.stem(word)
        return self._stem_cache[word]

    def process(self, text: str) -> list[str]:
        """Full pipeline: tokenize, drop stop words, optionally stem."""
        tokens = [t for t in self.tokenize(text) if t not in self.stopwords]
        if self.stem:
            tokens = [self._stem_word(t) for t in tokens]
        return tokens