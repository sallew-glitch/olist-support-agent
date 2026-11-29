"""Offline tests for the Phase 2 ladder, pool builder and translation parsing (no models, no network)."""

import random

import numpy as np
import pytest

from agent import pool as pl
from agent import review_index as ri
from agent import translate as tr
from agent.llm.base import TransientLLMError
from agent.retrieval import Constraints, ReviewIndex, bm25_match_expr, rrf
from fakes import FakeLLM, answer
from test_review_index import R_ACCENT, R_DUP1, R_DUP2, R_MULTI, ROWS, FakeEmbedder, write_reviews


# --- pure helpers -------------------------------------------------------------------------------------

def test_bm25_match_expr_ors_quoted_lowercase_tokens():
    assert bm25_match_expr("The delivery was LATE, the box!") == '"the" OR "delivery" OR "was" OR "late" OR "box"'
    assert bm25_match_expr('say "hi" OR drop') == '"say" OR "hi" OR "or" OR "drop"'  # no FTS syntax leaks through
    assert bm25_match_expr("!!! ...") is None


def test_rrf_sums_reciprocal_ranks_and_breaks_ties_by_doc_id():
    # 1 and 3 tie (1/61 + 1/63); 2 scores 2/62, which is lower. The tie goes to the lower doc_id.
    assert rrf([[1, 2, 3], [3, 2, 1]], k=60) == [1, 3, 2]
    assert rrf([[4], [2]]) == [2, 4]  # exact tie on score
    assert rrf([[5, 1], [5, 2]], k=60) == [5, 1, 2]
    assert rrf([[], [7]]) == [7]


def test_constraints_from_row_and_sql_are_parameterized():
    c = Constraints.from_row({"category": "x'; DROP TABLE docs; --", "seller_id": "", "min_score": "1",
                              "max_score": " 2 ", "date_from": "", "date_to": "2018-01-31"})
    assert c.active and c.min_score == 1 and c.max_score == 2 and c.seller_id is None
    sql, params = c.sql()
    assert "DROP" not in sql and params == ["x'; DROP TABLE docs; --", 1, 2, "2018-01-31"]
    assert not Constraints.from_row({}).active


# --- the ladder on a fixture index ----------------------------------------------------------------------

class FakeReranker:
    name, revision = "fake-reranker", "1" * 40

    def __init__(self):
        self.calls = []

    def score(self, query, passages):
        self.calls.append((query, passages))
        return [float(len(p)) for p in passages]  # longest passage first


@pytest.fixture
def index(tmp_path, db_path):
    csv_dir = tmp_path / "csv"
    csv_dir.mkdir()
    write_reviews(csv_dir / ri.REVIEWS_CSV, ROWS)
    ri.build_index(csv_dir, db_path, tmp_path / "out", FakeEmbedder(), log=lambda m: None)
    idx = ReviewIndex(tmp_path / "out", FakeEmbedder(), FakeReranker())
    yield idx
    idx.close()


def doc(index, review_id):
    return index.conn.execute("SELECT doc_id FROM docs WHERE review_id = ?", (review_id,)).fetchone()[0]


def test_every_rung_returns_results_and_latency(index):
    result = index.run("muito bom", "chegou muito atrasado", Constraints(), top_k=10)
    assert set(result.rankings) == {"R0", "R1", "R2", "R3", "R4", "R5"} == set(result.latency_ms)
    assert set(result.rankings["R0"]) == {doc(index, R_MULTI), doc(index, R_DUP1), doc(index, R_DUP2)}  # "muito" OR "bom"
    assert sorted(result.rankings["R1"]) == [0, 1, 2, 3]  # dense ranks every document
    assert result.rankings["R4"] == result.rankings["R3"]  # no constraints: R4 is R3
    assert all(v >= 0 for v in result.latency_ms.values())
    assert result.latency_ms["R2"] >= result.latency_ms["R0"]  # R2 includes R0's BM25 time
    query, _ = index.reranker.calls[-1]
    assert query == "chegou muito atrasado"  # the reranker sees the Portuguese query


def test_r4_only_returns_documents_meeting_constraints(index):
    c = Constraints(max_score=2)  # R_MULTI (1) and R_ACCENT (2)
    result = index.run("produto", "produto", c)
    allowed = {doc(index, R_MULTI), doc(index, R_ACCENT)}
    assert set(result.rankings["R4"]) == allowed and set(result.rankings["R5"]) <= allowed
    assert result.candidates == {"meet_constraints": 2}
    assert len(result.rankings["R1"]) == 4  # earlier rungs ignore constraints
    none = index.run("produto", "produto", Constraints(seller_id="0" * 32))
    assert none.rankings["R4"] == [] and none.rankings["R5"] == []


def test_r5_reorders_r4_by_reranker_score(index):
    result = index.run("muito", "muito", Constraints())
    texts = index.texts(result.rankings["R5"])
    lengths = [len(f"{t}\n{m}" if t else m) for t, m in (texts[d] for d in result.rankings["R5"])]
    assert lengths == sorted(lengths, reverse=True)


def test_index_refuses_a_different_query_embedder(tmp_path, db_path):
    csv_dir = tmp_path / "csv"
    csv_dir.mkdir()
    write_reviews(csv_dir / ri.REVIEWS_CSV, ROWS)
    ri.build_index(csv_dir, db_path, tmp_path / "out", FakeEmbedder(), log=lambda m: None)
    other = FakeEmbedder()
    other.revision = "f" * 40
    with pytest.raises(ValueError, match="does not match the index"):
        ReviewIndex(tmp_path / "out", other)


# --- pool -------------------------------------------------------------------------------------------------

def test_pool_merges_identical_texts_and_hides_rungs():
    docs = {1: ("ra", "", "Muito bom"), 2: ("rb", "", "Muito bom"), 3: ("rc", "Ruim", "Quebrou")}
    rankings = {"q2": {"R0": [1, 3], "R1": [2]}, "q1": {"R0": [3], "R5": [3]}}
    sheet, key = pl.build_pool(rankings, {"q1": "broken", "q2": "good"}, docs, random.Random(0))
    assert [r["query_id"] for r in sheet] == ["q1", "q2", "q2"]
    assert all(set(r) == set(pl.SHEET_COLUMNS) for r in sheet)  # no rung, rank, score or metadata
    by_item = {k["item_id"]: k for k in key}
    good = [k for k in key if k["query_id"] == "q2" and k["doc_ids"] == "1;2"]
    assert len(good) == 1 and good[0]["review_ids"] == "ra;rb"
    assert len(by_item) == len(sheet) == 3 and all(i.startswith("P") for i in by_item)
    assert pl.unique_texts(sheet) == {pl.text_hash("", "Muito bom"): "Muito bom",
                                      pl.text_hash("Ruim", "Quebrou"): "Ruim\nQuebrou"}


def test_write_rows_never_overwrites(tmp_path):
    pl.write_rows(tmp_path / "a.csv", ["x"], [{"x": 1}])
    with pytest.raises(FileExistsError):
        pl.write_rows(tmp_path / "a.csv", ["x"], [{"x": 2}])


# --- translation parsing and cost -----------------------------------------------------------------------

PRICES = {"fake-model": {"input_per_mtok": 1.0, "output_per_mtok": 2.0}}


def test_translate_query_strips_quotes_and_records_cost():
    llm = FakeLLM([answer('"A entrega atrasou"', usage=(100, 10))])
    text, record = tr.translate_query(llm, "The delivery was late", PRICES, "r01")
    assert text == "A entrega atrasou"
    assert record.estimated_cost_usd == pytest.approx((100 * 1.0 + 10 * 2.0) / 1e6)
    assert llm.calls[0]["tools"] == []


def test_translate_query_retries_transient_errors_and_rejects_bad_replies():
    llm = FakeLLM([TransientLLMError("busy", 529), answer("Entrega atrasada")])
    text, record = tr.translate_query(llm, "late", PRICES, "r01", sleep=lambda s: None)
    assert text == "Entrega atrasada" and record.attempts == 2
    with pytest.raises(tr.TranslationError, match="one-line"):
        tr.translate_query(FakeLLM([answer("Opção 1\nOpção 2")]), "late", PRICES, "r02")
    with pytest.raises(tr.TranslationError, match="stop reason"):
        tr.translate_query(FakeLLM([answer("Entr", stop_reason="max_tokens")]), "late", PRICES, "r03")


def test_translate_batch_checks_ids_and_accepts_code_fences():
    ok = FakeLLM([answer('```json\n{"a": "Very good", "b": "It broke"}\n```')])
    out, _ = tr.translate_batch(ok, {"a": "Muito bom", "b": "Quebrou"}, PRICES, "batch 1")
    assert out == {"a": "Very good", "b": "It broke"}
    with pytest.raises(tr.TranslationError, match="ids do not match"):
        tr.translate_batch(FakeLLM([answer('{"a": "Very good"}')]), {"a": "x", "b": "y"}, PRICES, "batch 2")
    with pytest.raises(tr.TranslationError, match="not JSON"):
        tr.translate_batch(FakeLLM([answer("Sure! Here you go")]), {"a": "x"}, PRICES, "batch 3")
    with pytest.raises(tr.TranslationError, match="empty"):
        tr.translate_batch(FakeLLM([answer('{"a": " "}')]), {"a": "x"}, PRICES, "batch 4")


def test_summarize_totals():
    recs = [tr.CallRecord("a", 10, 5, 0.001, 100.0, 1, "end_turn"), tr.CallRecord("b", 20, 5, 0.002, 300.0, 2, "end_turn")]
    s = tr.summarize(recs)
    assert s["calls"] == 2 and s["input_tokens"] == 30 and s["retries"] == 1
    assert s["estimated_cost_usd"] == pytest.approx(0.003)
    assert np.isclose(s["latency_ms_p50"], 300.0)
