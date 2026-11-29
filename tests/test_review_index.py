"""Offline tests for the Phase 2 review index builder (fake embedder; no model, no network)."""

import csv
import hashlib
import sqlite3

import numpy as np
import pytest

from agent import review_index as ri
from conftest import ORDER_EARLY, ORDER_LATE, ORDER_SHIPPED, SELLER_1, SELLER_2

HEADER = ["review_id", "order_id", "review_score", "review_comment_title", "review_comment_message",
          "review_creation_date", "review_answer_timestamp"]
R_MULTI, R_ACCENT, R_DUP1, R_DUP2, R_TITLE_ONLY, R_EMPTY = (c * 32 for c in "mnopqx")


def write_reviews(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        w.writerows(rows)


ROWS = [
    # one review covering two orders: indexed once, linked to both
    (R_MULTI, ORDER_LATE, "1", "Atraso", "Chegou muito atrasado", "2018-01-20 00:00:00", "2018-01-21 00:00:00"),
    (R_MULTI, ORDER_EARLY, "1", "Atraso", "Chegou muito atrasado", "2018-01-20 00:00:00", "2018-01-21 00:00:00"),
    (R_ACCENT, ORDER_SHIPPED, "2", "", " O produto não chegou ", "2018-03-10 00:00:00", "2018-03-11 00:00:00"),
    (R_DUP1, ORDER_EARLY, "5", "", "Muito bom", "2018-02-10 00:00:00", "2018-02-11 00:00:00"),
    (R_DUP2, ORDER_EARLY, "5", "", "Muito bom", "2018-02-12 00:00:00", "2018-02-13 00:00:00"),
    (R_TITLE_ONLY, ORDER_EARLY, "4", "Recomendo", "", "2018-02-10 00:00:00", "2018-02-11 00:00:00"),
    (R_EMPTY, ORDER_EARLY, "5", "", "", "2018-02-10 00:00:00", "2018-02-11 00:00:00"),
]


class FakeEmbedder:
    name, revision = "fake-embedder", "0" * 40

    def __init__(self):
        self.seen = []

    def encode(self, texts):
        self.seen += texts
        rows = [np.frombuffer(hashlib.sha256(t.encode()).digest()[:16], dtype=np.uint8).astype(np.float32) + 1
                for t in texts]
        m = np.vstack(rows)
        return m / np.linalg.norm(m, axis=1, keepdims=True)


@pytest.fixture
def built(tmp_path, db_path):
    csv_dir = tmp_path / "csv"
    csv_dir.mkdir()
    write_reviews(csv_dir / ri.REVIEWS_CSV, ROWS)
    before = hashlib.sha256(db_path.read_bytes()).hexdigest()
    embedder = FakeEmbedder()
    facts = ri.build_index(csv_dir, db_path, tmp_path / "out", embedder, batch_size=2, log=lambda m: None)
    assert hashlib.sha256(db_path.read_bytes()).hexdigest() == before  # Phase 1 database untouched
    conn = sqlite3.connect(tmp_path / "out" / ri.INDEX_DB)
    yield conn, np.load(tmp_path / "out" / ri.EMBEDDINGS), facts, embedder
    conn.close()


def test_documents_one_per_review_with_a_message(built):
    conn, vectors, facts, _ = built
    docs = conn.execute("SELECT doc_id, review_id, review_score, title, message FROM docs ORDER BY doc_id").fetchall()
    assert [d[1] for d in docs] == sorted([R_MULTI, R_ACCENT, R_DUP1, R_DUP2])
    assert [d[0] for d in docs] == list(range(4))
    assert dict((d[1], d[4]) for d in docs)[R_ACCENT] == "O produto não chegou"  # stripped
    assert facts["docs"] == 4 and facts["rows_with_message"] == 5
    assert facts["title_only_reviews_skipped"] == 1
    assert facts["docs_on_several_orders"] == 1 and facts["duplicate_texts"] == 1
    assert vectors.shape == (4, 16) and vectors.dtype == np.float32


def test_embedding_row_k_is_doc_k(built):
    conn, vectors, _, embedder = built
    for doc_id, title, message in conn.execute("SELECT doc_id, title, message FROM docs"):
        expected = FakeEmbedder().encode([ri.passage_text(title, message)])[0]
        assert np.allclose(vectors[doc_id], expected)
    assert all(t.startswith("passage: ") for t in embedder.seen)
    assert "passage: Atraso\nChegou muito atrasado" in embedder.seen


def test_metadata_comes_through_the_orders(built):
    conn, *_ = built
    doc = dict(conn.execute("SELECT review_id, doc_id FROM docs"))
    orders = {o for (o,) in conn.execute("SELECT order_id FROM doc_orders WHERE doc_id = ?", (doc[R_MULTI],))}
    assert orders == {ORDER_LATE, ORDER_EARLY}
    sellers = {s for (s,) in conn.execute("SELECT seller_id FROM doc_sellers WHERE doc_id = ?", (doc[R_MULTI],))}
    assert sellers == {SELLER_1, SELLER_2}
    cats = {c for (c,) in conn.execute("SELECT category FROM doc_categories WHERE doc_id = ?", (doc[R_MULTI],))}
    assert "health_beauty" in cats  # English name where a translation exists


def test_fts_ignores_accents_and_ranks_with_bm25(built):
    conn, *_ = built
    hits = conn.execute("SELECT rowid FROM docs_fts WHERE docs_fts MATCH 'nao' ORDER BY bm25(docs_fts)").fetchall()
    accent = conn.execute("SELECT doc_id FROM docs WHERE review_id = ?", (R_ACCENT,)).fetchone()[0]
    assert [h[0] for h in hits] == [accent]


def test_meta_records_model_and_counts(built):
    conn, *_ = built
    meta = {k: v for k, v in conn.execute("SELECT key, value FROM meta")}
    assert meta["embed_model"] == '"fake-embedder"' and meta["embed_model_revision"] == f'"{"0" * 40}"'
    assert meta["fts_tokenizer"] == '"unicode61 remove_diacritics 2"'


def test_inconsistent_repeated_review_is_refused(tmp_path):
    rows = [ROWS[0], ROWS[1][:4] + ("Chegou atrasado",) + ROWS[1][5:]]
    write_reviews(tmp_path / "r.csv", rows)
    with pytest.raises(ValueError, match="differing text, score or date"):
        ri.load_docs(tmp_path / "r.csv")
