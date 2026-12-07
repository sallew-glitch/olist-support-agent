"""Phase 2 scoring: hit@k and MRR@10 per rung from the hand labels (see retrieval/PROTOCOL.md, "Metrics").

Pure functions, no file or database access, so they can be tested on small made-up inputs.

- A label belongs to a text: the key maps each labeled item to every document with that text.
- Relevant = label "yes" and the document meets the query's metadata constraints. The lenient variant
  also counts "unclear" as relevant. Constraints are checked per document, because two copies of one
  text can belong to different orders.
- Every ranked document must have a label. A ranked document with no label stops the scoring (no unjudged
  results are ever treated as "no").
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CUTOFFS = (1, 5, 10)
VARIANTS = {"strict": ("yes",), "lenient": ("yes", "unclear")}


class UnjudgedError(ValueError):
    pass


def doc_labels(sheet: list[dict], key: list[dict]) -> dict[tuple[str, int], str]:
    """(query_id, doc_id) -> label, joining the sheet (labels) to the key (documents) on item_id."""
    labels = {r["item_id"]: (r["query_id"], r["label"].strip()) for r in sheet}
    out = {}
    for k in key:
        if k["item_id"] not in labels:
            raise UnjudgedError(f"key item {k['item_id']} is not in the sheet")
        query_id, label = labels[k["item_id"]]
        if query_id != k["query_id"]:
            raise ValueError(f"item {k['item_id']}: sheet says {query_id}, key says {k['query_id']}")
        if label not in ("yes", "no", "unclear"):
            raise UnjudgedError(f"item {k['item_id']} has label {label!r}")
        for doc in k["doc_ids"].split(";"):
            out[(query_id, int(doc))] = label
    return out


@dataclass
class QueryScore:
    query_id: str
    rung: str
    first_relevant: int | None  # 1-based rank of the first relevant document in the top 10, or None
    relevant_in_top10: int
    unclear_in_top10: int
    failed_constraints_in_top10: int
    returned: int

    def hit(self, k: int) -> bool:
        return self.first_relevant is not None and self.first_relevant <= k

    @property
    def rr(self) -> float:
        return 1.0 / self.first_relevant if self.first_relevant is not None else 0.0


def score_query(query_id: str, rung: str, ranked: list[int], labels: dict[tuple[str, int], str],
                meets: set[int] | None, relevant_labels: tuple[str, ...], top_k: int = 10) -> QueryScore:
    """ranked: doc_ids best first. meets: doc_ids meeting the query's constraints (None = no constraints)."""
    first, relevant, unclear, failed = None, 0, 0, 0
    for rank, doc in enumerate(ranked[:top_k], 1):
        if (query_id, doc) not in labels:
            raise UnjudgedError(f"{query_id} {rung} rank {rank}: doc {doc} has no label")
        label = labels[(query_id, doc)]
        ok = meets is None or doc in meets
        failed += not ok
        unclear += label == "unclear"
        if ok and label in relevant_labels:
            relevant += 1
            if first is None:
                first = rank
    return QueryScore(query_id, rung, first, relevant, unclear, failed, min(len(ranked), top_k))


def summarize(scores: list[QueryScore]) -> dict:
    n = len(scores)
    out = {"queries": n}
    for k in CUTOFFS:
        hits = sum(s.hit(k) for s in scores)
        out[f"hit@{k}"] = hits
        out[f"hit@{k}_rate"] = hits / n if n else float("nan")
    out["mrr@10"] = sum(s.rr for s in scores) / n if n else float("nan")
    return out


def percentile(values: list[float], q: float) -> float:
    """Linear interpolation between the closest ranks (numpy's default method)."""
    return float(np.percentile(np.asarray(values, dtype=float), q))
