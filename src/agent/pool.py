"""Phase 2 labeling pool (see retrieval/PROTOCOL.md, "Labeling").

For each query, the pool is the union of every rung's top 10. Documents with identical text (title and
message) are one item, labeled once. The sheet the labeler sees has no rung, rank, score or metadata, and
items are shuffled within each query. The key maps each item back to its documents.
"""

from __future__ import annotations

import csv
import hashlib
import random
from pathlib import Path

SHEET_COLUMNS = ["item_id", "query_id", "query_en", "title_pt", "message_pt", "text_en", "label", "note"]
KEY_COLUMNS = ["item_id", "query_id", "doc_ids", "review_ids", "text_hash"]
RANKING_COLUMNS = ["query_id", "rung", "rank", "doc_id", "review_id", "score"]


def text_hash(title: str, message: str) -> str:
    return hashlib.sha256(f"{title}\x1f{message}".encode("utf-8")).hexdigest()[:16]


def build_pool(rankings: dict[str, dict[str, list[int]]], queries: dict[str, str],
               docs: dict[int, tuple[str, str, str]], rng: random.Random) -> tuple[list[dict], list[dict]]:
    """rankings: query_id -> rung -> doc_ids (top 10). queries: query_id -> English query (no constraints).
    docs: doc_id -> (review_id, title, message). Returns (sheet rows, key rows)."""
    sheet, key = [], []
    used_ids: set[str] = set()
    for query_id in sorted(rankings):
        groups: dict[str, list[int]] = {}
        for rung in sorted(rankings[query_id]):
            for doc in rankings[query_id][rung]:
                title, message = docs[doc][1], docs[doc][2]
                ids = groups.setdefault(text_hash(title, message), [])
                if doc not in ids:
                    ids.append(doc)
        items = sorted(groups.items())
        rng.shuffle(items)
        for h, doc_ids in items:
            while True:
                item_id = f"P{rng.randrange(10000, 100000)}"
                if item_id not in used_ids:
                    used_ids.add(item_id)
                    break
            first = docs[doc_ids[0]]
            sheet.append({"item_id": item_id, "query_id": query_id, "query_en": queries[query_id],
                          "title_pt": first[1], "message_pt": first[2], "text_en": "", "label": "", "note": ""})
            doc_ids = sorted(doc_ids)
            key.append({"item_id": item_id, "query_id": query_id, "doc_ids": ";".join(map(str, doc_ids)),
                        "review_ids": ";".join(docs[d][0] for d in doc_ids), "text_hash": h})
    return sheet, key


def write_rows(path: Path, columns: list[str], rows: list[dict], force: bool = False) -> None:
    if path.exists() and not force:
        raise FileExistsError(f"{path} exists; refusing to overwrite (use --force)")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def unique_texts(sheet: list[dict]) -> dict[str, str]:
    """text_hash -> text to translate (title and message on separate lines), one entry per distinct text."""
    out = {}
    for row in sheet:
        h = text_hash(row["title_pt"], row["message_pt"])
        out.setdefault(h, f"{row['title_pt']}\n{row['message_pt']}" if row["title_pt"] else row["message_pt"])
    return out
