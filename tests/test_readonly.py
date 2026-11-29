import hashlib
import sqlite3

import pytest

from agent.db import connect_readonly
from agent.tools import TOOLS, execute_tool
from conftest import ORDER_LATE, SELLER_1


@pytest.mark.parametrize(
    "statement",
    [
        "INSERT INTO sellers VALUES ('x', '1', 'c', 'S')",
        "UPDATE orders SET order_status = 'canceled'",
        "DELETE FROM orders",
        "DROP TABLE orders",
        "CREATE TABLE evil (x)",
        "ATTACH DATABASE 'other.db' AS other",
        "PRAGMA query_only = OFF",
        "PRAGMA writable_schema = ON",
        "PRAGMA journal_mode = WAL",
        "PRAGMA data_version = 5",  # only *reading* data_version is allowed (FTS5 needs it)
    ],
)
def test_connection_cannot_write(conn, statement, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # so a failed ATTACH guard could not leave a file in the repo
    with pytest.raises(sqlite3.DatabaseError):
        conn.execute(statement)
    assert not (tmp_path / "other.db").exists()


def test_file_is_read_only_even_without_other_guards(db_path):
    # Remove the authorizer and switch query_only off: the read-only file mode still refuses writes.
    c = connect_readonly(db_path)
    c.set_authorizer(None)
    c.execute("PRAGMA query_only = OFF")
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        c.execute("DELETE FROM orders")
    c.close()


def test_running_every_tool_leaves_file_unchanged(db_path):
    before = hashlib.sha256(db_path.read_bytes()).hexdigest()
    c = connect_readonly(db_path)
    for name in TOOLS:
        arg = {"seller_id": SELLER_1} if name == "get_seller_stats" else {"order_id": ORDER_LATE}
        assert "error" not in execute_tool(c, name, arg)
    c.close()
    assert hashlib.sha256(db_path.read_bytes()).hexdigest() == before


def test_missing_database_raises_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="prepare_data"):
        connect_readonly(tmp_path / "nope.db")


def test_fts5_search_works_read_only_and_leaves_file_unchanged(tmp_path):
    """The Phase 2 review index is an FTS5 table; it must be searchable through the same read-only guards."""
    path = tmp_path / "fts.db"
    w = sqlite3.connect(path)
    w.executescript("""
        CREATE TABLE docs (doc_id INTEGER PRIMARY KEY, message TEXT);
        INSERT INTO docs VALUES (0, 'O produto não chegou'), (1, 'Entrega rápida');
        CREATE VIRTUAL TABLE docs_fts USING fts5(message, content='docs', content_rowid='doc_id',
                                                 tokenize='unicode61 remove_diacritics 2');
        INSERT INTO docs_fts(docs_fts) VALUES ('rebuild');
    """)
    w.commit()
    w.close()
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    conn = connect_readonly(path)
    hits = conn.execute("SELECT rowid FROM docs_fts WHERE docs_fts MATCH 'nao OR rapida' ORDER BY rowid").fetchall()
    assert [h[0] for h in hits] == [0, 1]
    assert conn.execute("PRAGMA data_version").fetchone()[0] >= 1
    with pytest.raises(sqlite3.DatabaseError):
        conn.execute("INSERT INTO docs_fts(docs_fts) VALUES ('rebuild')")
    conn.close()
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before
