"""Phase 2: the retrieval ladder over the review index (see retrieval/PROTOCOL.md).

R0 bm25-en    FTS5 BM25 on the English query (tokens joined with OR)
R1 dense-en   multilingual-e5-small, English query, cosine similarity over all documents
R2 hybrid-en  RRF (k=60) of R0 and R1, each cut to its top 100
R3 hybrid-pt  RRF of BM25 on the Portuguese query translation and R1
R4 filtered   R3 computed only over documents that meet the query's metadata constraints
R5 reranked   R4's top 50 re-scored by a multilingual cross-encoder (Portuguese query)

Latency: each component (BM25 query, query embedding, dense search, constraint lookup, fusion,
reranking) is timed once per query. A rung's latency is the sum of the components it uses, so rungs that
share a component are not double-timed. Translation is done in advance and is not included; its own
API latency is recorded separately when the queries are translated.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

from agent.db import connect_readonly
from agent.review_index import EMBEDDINGS, INDEX_DB, query_text

RUNGS = ("R0", "R1", "R2", "R3", "R4", "R5")
RUNG_NAMES = {"R0": "bm25-en", "R1": "dense-en", "R2": "hybrid-en", "R3": "hybrid-pt", "R4": "filtered",
              "R5": "reranked"}
RRF_K = 60
FUSE_DEPTH = 100
RERANK_DEPTH = 50
RERANK_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
_TOKEN = re.compile(r"\w+", re.UNICODE)


def bm25_match_expr(query: str) -> str | None:
    """FTS5 MATCH expression: lowercased word tokens, each quoted, joined with OR (any word may match).
    None when the query has no word tokens."""
    tokens = list(dict.fromkeys(t.lower() for t in _TOKEN.findall(query)))
    return " OR ".join(f'"{t}"' for t in tokens) or None


def rrf(rankings: list[list[int]], k: int = RRF_K) -> list[int]:
    """Reciprocal rank fusion: score = sum of 1 / (k + rank), ranks from 1. Ties broken by doc_id."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, 1):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda d: (-scores[d], d))


@dataclass(frozen=True)
class Constraints:
    category: str | None = None
    seller_id: str | None = None
    min_score: int | None = None
    max_score: int | None = None
    date_from: str | None = None  # YYYY-MM-DD, inclusive
    date_to: str | None = None    # YYYY-MM-DD, inclusive

    @classmethod
    def from_row(cls, row: dict) -> "Constraints":
        def text(key):
            value = (row.get(key) or "").strip()
            return value or None

        def number(key):
            value = text(key)
            return int(value) if value is not None else None

        return cls(text("category"), text("seller_id"), number("min_score"), number("max_score"),
                   text("date_from"), text("date_to"))

    @property
    def active(self) -> bool:
        return any(v is not None for v in vars(self).values())

    def sql(self) -> tuple[str, list]:
        """SELECT of the doc_ids meeting every constraint (parameterized)."""
        where, params = [], []
        if self.category is not None:
            where.append("d.doc_id IN (SELECT doc_id FROM doc_categories WHERE category = ?)")
            params.append(self.category)
        if self.seller_id is not None:
            where.append("d.doc_id IN (SELECT doc_id FROM doc_sellers WHERE seller_id = ?)")
            params.append(self.seller_id)
        if self.min_score is not None:
            where.append("d.review_score >= ?")
            params.append(self.min_score)
        if self.max_score is not None:
            where.append("d.review_score <= ?")
            params.append(self.max_score)
        if self.date_from is not None:
            where.append("date(d.review_creation_date) >= ?")
            params.append(self.date_from)
        if self.date_to is not None:
            where.append("date(d.review_creation_date) <= ?")
            params.append(self.date_to)
        return "SELECT d.doc_id FROM docs d" + (" WHERE " + " AND ".join(where) if where else ""), params


class QueryEmbedder(Protocol):
    name: str
    revision: str

    def encode(self, texts: list[str]) -> np.ndarray: ...


class Reranker(Protocol):
    name: str
    revision: str

    def score(self, query: str, passages: list[str]) -> list[float]: ...


@dataclass
class QueryResult:
    rankings: dict[str, list[int]]               # rung -> doc_ids, best first (top_k)
    scores: dict[str, list[float]]               # rung -> score per returned doc (rung's own scale)
    latency_ms: dict[str, float]                 # rung -> summed component time
    components_ms: dict[str, float] = field(default_factory=dict)
    candidates: dict[str, int] = field(default_factory=dict)  # e.g. how many docs meet the constraints


class ReviewIndex:
    """Read-only access to data/reviews.db and the embeddings."""

    def __init__(self, data_dir: Path, embedder: QueryEmbedder, reranker: Reranker | None = None):
        self.conn = connect_readonly(Path(data_dir) / INDEX_DB)
        self.vectors = np.load(Path(data_dir) / EMBEDDINGS)
        self.meta = {k: json.loads(v) for k, v in self.conn.execute("SELECT key, value FROM meta")}
        n_docs = self.conn.execute("SELECT COUNT(*) FROM docs").fetchone()[0]
        if self.vectors.shape[0] != n_docs:
            raise ValueError(f"{self.vectors.shape[0]} embeddings for {n_docs} documents: rebuild the index")
        if embedder.name != self.meta["embed_model"] or embedder.revision != self.meta["embed_model_revision"]:
            raise ValueError(f"query embedder {embedder.name}@{embedder.revision} does not match the index "
                             f"({self.meta['embed_model']}@{self.meta['embed_model_revision']})")
        self.embedder = embedder
        self.reranker = reranker

    def close(self) -> None:
        self.conn.close()

    def texts(self, doc_ids: list[int]) -> dict[int, tuple[str, str]]:
        if not doc_ids:
            return {}
        marks = ",".join("?" * len(doc_ids))
        rows = self.conn.execute(f"SELECT doc_id, title, message FROM docs WHERE doc_id IN ({marks})", doc_ids)
        return {r["doc_id"]: (r["title"], r["message"]) for r in rows}

    def bm25(self, query: str, n: int, allowed: np.ndarray | None = None) -> list[tuple[int, float]]:
        """(doc_id, bm25) best first. FTS5's bm25() is lower-is-better; returned as-is."""
        expr = bm25_match_expr(query)
        if expr is None:
            return []
        sql = "SELECT rowid, bm25(docs_fts) AS s FROM docs_fts WHERE docs_fts MATCH ? ORDER BY s, rowid"
        if allowed is None:
            return [(r[0], r[1]) for r in self.conn.execute(sql + " LIMIT ?", (expr, n))]
        out = []
        for doc, score in self.conn.execute(sql, (expr,)):
            if allowed[doc]:
                out.append((doc, score))
                if len(out) == n:
                    break
        return out

    def embed_query(self, query: str) -> np.ndarray:
        return np.asarray(self.embedder.encode([query_text(query)]), dtype=np.float32)[0]

    def dense(self, qvec: np.ndarray, n: int, allowed: np.ndarray | None = None) -> list[tuple[int, float]]:
        sims = self.vectors @ qvec
        if allowed is not None:
            sims = np.where(allowed, sims, -np.inf)
        n = min(n, int(np.isfinite(sims).sum()))
        if n == 0:
            return []
        top = np.argpartition(-sims, n - 1)[:n]
        order = sorted(top.tolist(), key=lambda d: (-sims[d], d))
        return [(d, float(sims[d])) for d in order]

    def allowed(self, constraints: Constraints) -> np.ndarray:
        sql, params = constraints.sql()
        mask = np.zeros(self.vectors.shape[0], dtype=bool)
        ids = [r[0] for r in self.conn.execute(sql, params)]
        mask[ids] = True
        return mask

    def filtered_hybrid(self, query_en: str, query_pt: str, constraints: Constraints,
                        top_k: int) -> tuple[list[int], int]:
        """R4 alone, for the agent's search tool: the same ranking as run()'s R4 without computing the other
        rungs. Returns (doc_ids best first, number of documents meeting the constraints)."""
        qvec = self.embed_query(query_en)
        mask = self.allowed(constraints) if constraints.active else None
        ranked = rrf([[d for d, _ in self.bm25(query_pt, FUSE_DEPTH, mask)],
                      [d for d, _ in self.dense(qvec, FUSE_DEPTH, mask)]])
        return ranked[:top_k], int(mask.sum()) if mask is not None else int(self.vectors.shape[0])

    def run(self, query_en: str, query_pt: str, constraints: Constraints, top_k: int = 10) -> QueryResult:
        t: dict[str, float] = {}

        def timed(name, fn):
            start = time.perf_counter()
            value = fn()
            t[name] = (time.perf_counter() - start) * 1000
            return value

        bm_en = timed("bm25_en", lambda: self.bm25(query_en, FUSE_DEPTH))
        qvec = timed("embed_query", lambda: self.embed_query(query_en))
        dense_all = timed("dense", lambda: self.dense(qvec, FUSE_DEPTH))
        r2 = timed("fuse_r2", lambda: rrf([[d for d, _ in bm_en], [d for d, _ in dense_all]]))
        bm_pt = timed("bm25_pt", lambda: self.bm25(query_pt, FUSE_DEPTH))
        r3 = timed("fuse_r3", lambda: rrf([[d for d, _ in bm_pt], [d for d, _ in dense_all]]))

        if constraints.active:
            mask = timed("constraints", lambda: self.allowed(constraints))
            bm_pt_f = timed("bm25_pt_filtered", lambda: self.bm25(query_pt, FUSE_DEPTH, mask))
            dense_f = timed("dense_filtered", lambda: self.dense(qvec, FUSE_DEPTH, mask))
            r4 = timed("fuse_r4", lambda: rrf([[d for d, _ in bm_pt_f], [d for d, _ in dense_f]]))
            r4_parts = ["constraints", "bm25_pt_filtered", "embed_query", "dense_filtered", "fuse_r4"]
            candidates = {"meet_constraints": int(mask.sum())}
        else:
            r4, r4_parts, candidates = r3, ["bm25_pt", "embed_query", "dense", "fuse_r3"], {}

        rankings = {"R0": [d for d, _ in bm_en][:top_k], "R1": [d for d, _ in dense_all][:top_k],
                    "R2": r2[:top_k], "R3": r3[:top_k], "R4": r4[:top_k]}
        scores = {"R0": [s for _, s in bm_en][:top_k], "R1": [s for _, s in dense_all][:top_k]}
        r5_parts = []
        if self.reranker is not None:
            pool = r4[:RERANK_DEPTH]
            texts = self.texts(pool)

            def rerank():
                passages = [f"{texts[d][0]}\n{texts[d][1]}" if texts[d][0] else texts[d][1] for d in pool]
                s = self.reranker.score(query_pt, passages) if pool else []
                return sorted(zip(pool, s, range(len(pool))), key=lambda x: (-x[1], x[2]))

            ranked = timed("rerank", rerank)
            rankings["R5"] = [d for d, _, _ in ranked][:top_k]
            scores["R5"] = [float(s) for _, s, _ in ranked][:top_k]
            r5_parts = r4_parts + ["rerank"]

        parts = {"R0": ["bm25_en"], "R1": ["embed_query", "dense"],
                 "R2": ["bm25_en", "embed_query", "dense", "fuse_r2"],
                 "R3": ["bm25_pt", "embed_query", "dense", "fuse_r3"], "R4": r4_parts}
        if r5_parts:
            parts["R5"] = r5_parts
        latency = {rung: round(sum(t[p] for p in ps), 2) for rung, ps in parts.items()}
        return QueryResult(rankings, scores, latency, {k: round(v, 2) for k, v in t.items()}, candidates)


def _snapshot(model: str, revision: str | None) -> Path:
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model, revision=revision, ignore_patterns=[
        "onnx/*", "openvino/*", "*.onnx", "*.h5", "*.msgpack", "*.ot", "pytorch_model.bin", "tf_model*",
        "flax_model*", "rust_model*"]))


class CrossEncoderReranker:
    """Multilingual cross-encoder from a pinned Hugging Face snapshot, on CPU."""

    def __init__(self, model: str = RERANK_MODEL, revision: str | None = None):
        from sentence_transformers import CrossEncoder

        path = _snapshot(model, revision)
        self.name, self.revision = model, path.name
        self._model = CrossEncoder(str(path), device="cpu")

    def score(self, query: str, passages: list[str]) -> list[float]:
        return [float(s) for s in self._model.predict([(query, p) for p in passages], batch_size=32,
                                                       show_progress_bar=False)]
