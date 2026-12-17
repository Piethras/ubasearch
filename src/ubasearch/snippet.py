from __future__ import annotations

from .textproc import TextProcessor


def make_snippet(
    text: str,
    query_terms: list[str],
    processor: TextProcessor,
    width: int = 25,
    mark: tuple[str, str] = ("*", "*"),
) -> str:
    words = text.split()
    if not words:
        return ""
    wanted = set(query_terms)

    def matches(word: str) -> bool:
        return any(term in wanted for term in processor.process(word))

    hits = [i for i, word in enumerate(words) if matches(word)]
    first = hits[0] if hits else 0
    start = max(0, min(first - width // 3, len(words) - width))
    end = min(len(words), start + width)
    window = [
        f"{mark[0]}{word}{mark[1]}" if matches(word) else word
        for word in words[start:end]
    ]
    return ("... " if start > 0 else "") + " ".join(window) + (" ..." if end < len(words) else "")