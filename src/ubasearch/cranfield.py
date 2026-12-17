from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

_FIELD_RE = re.compile(r"^\.[TABW]$")

# Cleverdon's scale: SMALL code = MORE relevant. The code -1 is not part of the
# scale: it is never counted as relevant and gets gain 0.
RELEVANT_CODES = (1, 2, 3, 4)      # binary relevance for P@10 and MAP
GAIN = {1: 4, 2: 3, 3: 2, 4: 1}    # graded gain for nDCG@10


def parse_cranfield(text: str) -> list[dict]:
    records = []
    for block in re.split(r"^\.I ", text, flags=re.M)[1:]:
        lines = block.split("\n")
        record, field = {"id": int(lines[0])}, None
        for line in lines[1:]:
            stripped = line.strip()
            if _FIELD_RE.match(stripped):
                field = stripped[1]
                record[field] = ""
            elif field:
                record[field] += stripped + " "
        for key in "TABW":
            if key in record:
                record[key] = record[key].strip()
        records.append(record)
    return records


def parse_qrels(text: str) -> dict[int, dict[int, int]]:
    qrels: dict[int, dict[int, int]] = defaultdict(dict)
    for line in text.strip().split("\n"):
        parts = line.split()
        if len(parts) != 3:
            continue
        qid, doc_id, code = map(int, parts)
        qrels[qid][doc_id] = code
    return qrels


def relevant_set(
    judgments: dict[int, int], codes: tuple[int, ...] = RELEVANT_CODES
) -> set[int]:
    return {doc_id for doc_id, code in judgments.items() if code in codes}


def doc_text(doc: dict) -> str:
    return f"{doc.get('T', '')} {doc.get('W', '')}".strip()


def _read(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8", errors="replace")


def load_documents(path: str | Path) -> list[dict]:
    return parse_cranfield(_read(path))


def load_queries(path: str | Path) -> list[dict]:
    """Load queries and add "qid": the position in the file (1, 2, 3, ...).

    cranqrel numbers queries by position, NOT by the .I number.
    """
    queries = parse_cranfield(_read(path))
    for position, query in enumerate(queries, start=1):
        query["qid"] = position
    return queries


def load_qrels(path: str | Path) -> dict[int, dict[int, int]]:
    return parse_qrels(_read(path))