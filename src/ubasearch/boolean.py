"""Boolean and phrase queries over the positional index (M3).

Grammar (precedence NOT, then AND, then OR; brackets override; two terms with
no operator between them mean AND):

    expr    := and_expr ( OR and_expr )*
    and_expr:= [NOT] primary ( [AND] [NOT] primary )*
    primary := "(" expr ")" | "quoted phrase" | term

AND, OR and NOT must be written in capital letters. Every term and phrase goes
through the same TextProcessor as the documents.
"""

from __future__ import annotations

import re

from .index import InvertedIndex
from .textproc import TextProcessor

_TOKEN_RE = re.compile(r'"[^"]*"|\(|\)|[^\s()"]+')
_OPERATORS = {"AND", "OR", "NOT"}


class QueryError(ValueError):
    """The query text is malformed; the message is meant for the user."""


# ---- the three postings merges: each walks two sorted lists once ----

def intersect(a: list[int], b: list[int]) -> list[int]:
    """AND: documents in both lists."""
    i = j = 0
    out: list[int] = []
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            out.append(a[i])
            i += 1
            j += 1
        elif a[i] < b[j]:
            i += 1
        else:
            j += 1
    return out


def union(a: list[int], b: list[int]) -> list[int]:
    """OR: documents in either list."""
    i = j = 0
    out: list[int] = []
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            out.append(a[i])
            i += 1
            j += 1
        elif a[i] < b[j]:
            out.append(a[i])
            i += 1
        else:
            out.append(b[j])
            j += 1
    out.extend(a[i:])
    out.extend(b[j:])
    return out


def and_not(a: list[int], b: list[int]) -> list[int]:
    """AND NOT: documents in a that are not in b."""
    i = j = 0
    out: list[int] = []
    while i < len(a):
        if j >= len(b) or a[i] < b[j]:
            out.append(a[i])
            i += 1
        elif a[i] == b[j]:
            i += 1
            j += 1
        else:
            j += 1
    return out


class BooleanSearcher:
    """Answers Boolean and phrase queries with the positional index."""

    def __init__(self, index: InvertedIndex, processor: TextProcessor) -> None:
        self.index = index
        self.processor = processor
        self.all_docs = sorted(index.doc_len)

    def search(self, query: str) -> list[int]:
        """Sorted document numbers matching the query; raises QueryError."""
        if query.count('"') % 2:
            raise QueryError("Unbalanced quotation marks.")
        tokens = _TOKEN_RE.findall(query)
        if not tokens:
            raise QueryError("The query is empty.")
        return _Parser(self, tokens).parse()

    def term(self, word: str) -> list[int]:
        """Documents containing the word (all its parts, if it splits in several)."""
        terms = self.processor.process(word)
        if not terms:
            return []                      # for example a stop word
        return self._all_of(terms)

    def phrase(self, text: str) -> list[int]:
        """Documents where the terms occur at consecutive positions."""
        terms = self.processor.process(text)
        if not terms:
            return []
        postings = self.index.postings
        matches = []
        for doc in self._all_of(terms):
            starts = postings[terms[0]][doc]
            later = [set(postings[t][doc]) for t in terms[1:]]
            if any(all(p + i in pos for i, pos in enumerate(later, start=1)) for p in starts):
                matches.append(doc)
        return matches

    def _all_of(self, terms: list[str]) -> list[int]:
        """Intersect the postings of the terms, shortest list first."""
        lists = sorted((self.index.doc_ids(t) for t in terms), key=len)
        result = lists[0]
        for other in lists[1:]:
            result = intersect(result, other)
        return result


class _Parser:
    """Recursive-descent parser that evaluates while it parses."""

    def __init__(self, searcher: BooleanSearcher, tokens: list[str]) -> None:
        self.searcher = searcher
        self.tokens = tokens
        self.pos = 0

    def peek(self) -> str | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def take(self) -> str | None:
        token = self.peek()
        self.pos += 1
        return token

    def parse(self) -> list[int]:
        result = self.or_expr()
        if self.peek() is not None:
            raise QueryError(f"Unexpected '{self.peek()}'.")
        return result

    def or_expr(self) -> list[int]:
        result = self.and_expr()
        while self.peek() == "OR":
            self.take()
            result = union(result, self.and_expr())
        return result

    def and_expr(self) -> list[int]:
        positives: list[list[int]] = []
        negatives: list[list[int]] = []
        while True:
            negated = False
            while self.peek() == "NOT":
                self.take()
                negated = not negated
            (negatives if negated else positives).append(self.primary())
            following = self.peek()
            if following == "AND":
                self.take()
            elif following is None or following in ("OR", ")"):
                break
            # otherwise: two operands side by side mean AND
        if positives:
            positives.sort(key=len)        # shortest list first (query optimisation)
            result = positives[0]
            for other in positives[1:]:
                result = intersect(result, other)
        else:
            result = self.searcher.all_docs
        for excluded in negatives:
            result = and_not(result, excluded)
        return result

    def primary(self) -> list[int]:
        token = self.take()
        if token is None:
            raise QueryError("The query ends too early: a search term is missing.")
        if token == "(":
            result = self.or_expr()
            if self.take() != ")":
                raise QueryError("Missing closing parenthesis.")
            return result
        if token in _OPERATORS or token == ")":
            raise QueryError(f"Expected a search term but found '{token}'.")
        if token.startswith('"'):
            return self.searcher.phrase(token[1:-1])
        return self.searcher.term(token)