"""Phase 2: the review search index (see retrieval/PROTOCOL.md).

Review text lives only here: in data/reviews.db and data/review_embeddings.npy, built by
scripts/build_review_index.py. Phase 1's data/olist.db still never contains review text.

One document per review_id that has a non-empty message. The dataset repeats a review_id on several
rows when one review covers several orders; text, score and date are identical on those rows (checked
at build time), so the review is indexed once and linked to all of its orders. Title-only reviews (no
message) are not indexed.

reviews.db tables:
  docs(doc_id, review_id, review_score, review_creation_date, title, message)
  docs_fts           FTS5 over title and message, accents ignored (unicode61 remove_diacritics 2)
  doc_orders(doc_id, order_id)
  doc_sellers(doc_id, seller_id)      via the orders' items (an order can have several sellers)
  doc_categories(doc_id, category)    English category name, else the Portuguese one
  meta(key, value)                    build facts: counts, model, model revision, timings
doc_id k is row k of the embeddings matrix (float32, L2-normalised).
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol

import numpy as np
import pandas as pd

from agent.db import connect_readonly

EMBED_MODEL = "intfloat/multilingual-e5-small"
FTS_TOKENIZER = "unicode61 remove_diacritics 2"
INDEX_DB = "reviews.db"
EMBEDDINGS = "review_embeddings.npy"
REVIEWS_CSV = "olist_order_reviews_dataset.csv"


class Embedder(Protocol):
    name: str
    revision: str

    def encode(self, texts: list[str]) -> np.ndarray:
        """L2-normalised float32 vectors, one row per text."""


def passage_text(title: str, message: str) -> str:
    """What the embedding model sees for a review (e5 models expect the "passage: " prefix)."""
    return "passage: " + (f"{title}\n{message}" if title else message)


def query_text(query: str) -> str:
    return "query: " + query


@dataclass(frozen=True)
class Docs:
    docs: pd.DataFrame        # doc_id, review_id, review_score, review_creation_date, title, message
    doc_orders: pd.DataFrame  # doc_id, order_id
    stats: dict


def load_docs(reviews_csv: Path) -> Docs:
    """Documents from the reviews CSV. Fails if a repeated review_id disagrees on text, score or date."""
    raw = pd.read_csv(reviews_csv, dtype=str, keep_default_na=False)
    for col in ("review_comment_title", "review_comment_message"):
        raw[col] = raw[col].str.strip()
    with_msg = raw[raw["review_comment_message"] != ""]
    keyed = with_msg.groupby("review_id")[["review_comment_title", "review_comment_message", "review_score",
                                             "review_creation_date"]].nunique()
    inconsistent = keyed[(keyed > 1).any(axis=1)]
    if len(inconsistent):
        raise ValueError(f"{len(inconsistent)} review_ids have differing text, score or date across rows, "
                         f"e.g. {inconsistent.index[0]}")

    first = with_msg.drop_duplicates("review_id").sort_values("review_id").reset_index(drop=True)
    docs = pd.DataFrame({
        "doc_id": range(len(first)),
        "review_id": first["review_id"],
        "review_score": first["review_score"].astype(int),
        "review_creation_date": first["review_creation_date"],
        "title": first["review_comment_title"],
        "message": first["review_comment_message"],
    })
    ids = dict(zip(docs["review_id"], docs["doc_id"]))
    doc_orders = (with_msg[["review_id", "order_id"]].drop_duplicates()
                  .assign(doc_id=lambda d: d["review_id"].map(ids))[["doc_id", "order_id"]]
                  .sort_values(["doc_id", "order_id"]).reset_index(drop=True))
    stats = {
        "csv_rows": len(raw),
        "rows_with_message": len(with_msg),
        "docs": len(docs),
        "title_only_reviews_skipped": int(((raw["review_comment_title"] != "") &
                                           (raw["review_comment_message"] == "")).sum()),
        "docs_on_several_orders": int((doc_orders.groupby("doc_id").size() > 1).sum()),
        "duplicate_texts": int(docs.duplicated(["title", "message"]).sum()),
    }
    return Docs(docs, doc_orders, stats)


def order_metadata(olist_db: Path, order_ids: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(order_id, seller_id) and (order_id, category) pairs from Phase 1's database, read-only."""
    conn = connect_readonly(olist_db)
    try:
        items = pd.read_sql_query(
            """SELECT DISTINCT i.order_id, i.seller_id,
                      COALESCE(t.product_category_name_english, p.product_category_name) AS category
               FROM order_items i
               LEFT JOIN products p ON p.product_id = i.product_id
               LEFT JOIN product_category_name_translation t ON t.product_category_name = p.product_category_name""",
            conn,
        )
    finally:
        conn.close()
    items = items[items["order_id"].isin(set(order_ids))]
    sellers = items[["order_id", "seller_id"]].drop_duplicates()
    categories = items[["order_id", "category"]].dropna().drop_duplicates()
    return sellers, categories


def write_index_db(path: Path, docs: Docs, sellers: pd.DataFrame, categories: pd.DataFrame, meta: dict) -> dict:
    """Write reviews.db. Returns extra build facts (row counts, FTS build seconds)."""
    conn = sqlite3.connect(path)
    try:
        conn.executescript(f"""
            CREATE TABLE docs (doc_id INTEGER PRIMARY KEY, review_id TEXT NOT NULL UNIQUE,
                               review_score INTEGER NOT NULL, review_creation_date TEXT NOT NULL,
                               title TEXT NOT NULL, message TEXT NOT NULL);
            CREATE TABLE doc_orders (doc_id INTEGER NOT NULL, order_id TEXT NOT NULL);
            CREATE TABLE doc_sellers (doc_id INTEGER NOT NULL, seller_id TEXT NOT NULL);
            CREATE TABLE doc_categories (doc_id INTEGER NOT NULL, category TEXT NOT NULL);
            CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE VIRTUAL TABLE docs_fts USING fts5(title, message, content='docs', content_rowid='doc_id',
                                                     tokenize='{FTS_TOKENIZER}');
        """)
        conn.executemany("INSERT INTO docs VALUES (?, ?, ?, ?, ?, ?)",
                         docs.docs.itertuples(index=False, name=None))
        conn.executemany("INSERT INTO doc_orders VALUES (?, ?)", docs.doc_orders.itertuples(index=False, name=None))
        linked = docs.doc_orders
        doc_sellers = linked.merge(sellers, on="order_id")[["doc_id", "seller_id"]].drop_duplicates()
        doc_categories = linked.merge(categories, on="order_id")[["doc_id", "category"]].drop_duplicates()
        conn.executemany("INSERT INTO doc_sellers VALUES (?, ?)", doc_sellers.itertuples(index=False, name=None))
        conn.executemany("INSERT INTO doc_categories VALUES (?, ?)",
                         doc_categories.itertuples(index=False, name=None))
        conn.executescript("""
            CREATE INDEX idx_doc_orders ON doc_orders (doc_id);
            CREATE INDEX idx_doc_sellers ON doc_sellers (seller_id, doc_id);
            CREATE INDEX idx_doc_categories ON doc_categories (category, doc_id);
            CREATE INDEX idx_docs_score_date ON docs (review_score, review_creation_date);
        """)
        start = time.perf_counter()
        conn.execute("INSERT INTO docs_fts(docs_fts) VALUES ('rebuild')")
        fts_seconds = round(time.perf_counter() - start, 2)
        extra = {
            "doc_sellers_rows": len(doc_sellers),
            "doc_categories_rows": len(doc_categories),
            "docs_without_seller": int(len(docs.docs) - doc_sellers["doc_id"].nunique()),
            "docs_without_category": int(len(docs.docs) - doc_categories["doc_id"].nunique()),
            "fts_build_seconds": fts_seconds,
        }
        conn.executemany("INSERT INTO meta VALUES (?, ?)",
                         [(k, json.dumps(v)) for k, v in {**meta, **extra}.items()])
        conn.commit()
    finally:
        conn.close()
    return extra


def embed_docs(docs: pd.DataFrame, embedder: Embedder, batch_size: int = 256,
               log: Callable[[str], None] = print) -> tuple[np.ndarray, float]:
    """Embeddings for every doc, in doc_id order, and the seconds it took."""
    texts = [passage_text(t, m) for t, m in zip(docs["title"], docs["message"])]
    start = time.perf_counter()
    parts = []
    for i in range(0, len(texts), batch_size):
        parts.append(np.asarray(embedder.encode(texts[i:i + batch_size]), dtype=np.float32))
        done = min(i + batch_size, len(texts))
        if done == len(texts) or (i // batch_size) % 20 == 0:
            log(f"embedded {done}/{len(texts)}")
    vectors = np.vstack(parts) if parts else np.zeros((0, 0), dtype=np.float32)
    return vectors, round(time.perf_counter() - start, 1)


def build_index(csv_dir: Path, olist_db: Path, out_dir: Path, embedder: Embedder,
                batch_size: int = 256, log: Callable[[str], None] = print) -> dict:
    """Build reviews.db and review_embeddings.npy in out_dir. Writes to temporary files and moves them into
    place only when both are complete. Returns the build facts (also stored in reviews.db's meta table)."""
    docs = load_docs(csv_dir / REVIEWS_CSV)
    log(f"documents: {docs.stats['docs']} (from {docs.stats['rows_with_message']} rows with a message)")
    sellers, categories = order_metadata(olist_db, docs.doc_orders["order_id"].unique().tolist())

    vectors, embed_seconds = embed_docs(docs.docs, embedder, batch_size, log)
    if vectors.shape[0] != len(docs.docs):
        raise ValueError(f"embedder returned {vectors.shape[0]} vectors for {len(docs.docs)} documents")
    norms = np.linalg.norm(vectors, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-3):
        raise ValueError("embeddings are not L2-normalised")

    meta = {**docs.stats, "embed_model": embedder.name, "embed_model_revision": embedder.revision,
            "embed_dim": int(vectors.shape[1]), "embed_seconds": embed_seconds, "fts_tokenizer": FTS_TOKENIZER,
            "built_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_db, tmp_npy = out_dir / (INDEX_DB + ".tmp"), out_dir / (EMBEDDINGS + ".tmp")
    for p in (tmp_db, tmp_npy):
        p.unlink(missing_ok=True)
    extra = write_index_db(tmp_db, docs, sellers, categories, meta)
    with open(tmp_npy, "wb") as f:
        np.save(f, vectors)
    os.replace(tmp_db, out_dir / INDEX_DB)
    os.replace(tmp_npy, out_dir / EMBEDDINGS)
    return {**meta, **extra}


class SentenceTransformerEmbedder:
    """multilingual-e5-small (or another model) from a pinned Hugging Face snapshot, on CPU."""

    def __init__(self, model: str = EMBED_MODEL, revision: str | None = None, local_files_only: bool = False):
        from huggingface_hub import snapshot_download
        from sentence_transformers import SentenceTransformer

        # Only the PyTorch safetensors weights and config/tokenizer files; skip ONNX/OpenVINO/TF/Flax copies.
        # local_files_only: load from the local cache, never the network (the agent's search tool uses this).
        path = Path(snapshot_download(model, revision=revision, local_files_only=local_files_only, ignore_patterns=[
            "onnx/*", "openvino/*", "*.onnx", "*.h5", "*.msgpack", "*.ot", "pytorch_model.bin", "tf_model*",
            "flax_model*", "rust_model*"]))
        self.name = model
        self.revision = path.name  # the snapshot folder is named by the commit hash
        self._model = SentenceTransformer(str(path), device="cpu")

    def encode(self, texts: list[str]) -> np.ndarray:
        return self._model.encode(texts, batch_size=64, normalize_embeddings=True, convert_to_numpy=True,
                                  show_progress_bar=False)
