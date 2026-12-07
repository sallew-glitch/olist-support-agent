"""Offline tests for the search_reviews tool (Phase 2): no models, no network, a fixture index."""

import json

import pytest

from agent import review_index as ri
from agent.loop import SYSTEM_PROMPT, SYSTEM_PROMPT_SEARCH, Limits, run_agent
from agent.retrieval import Constraints, ReviewIndex
from agent.review_search import MAX_ORDER_IDS, NOTE, TEXT_CHARS, ReviewSearch, missing_files
from agent.tools import MAX_RESULT_CHARS, SEARCH_MAX_LIMIT, TOOLS, execute_tool, tool_specs
from agent.trace import Tracer
from conftest import ORDER_EARLY, ORDER_LATE, SELLER_1
from fakes import FakeLLM, answer, tool_calls
from test_review_index import R_MULTI, ROWS, FakeEmbedder, write_reviews

PHASE1_TOOLS = ["get_order_status", "get_delivery_performance", "get_order_items", "get_order_payments",
                "get_seller_stats"]
# Worst case for result size: title + message longer than the clip, with accents and quotes to escape.
LONG = 'Ótimo "produto", não chegou à minha casa; ' * 8
LONG_ROWS = [(f"{i:032x}", ORDER_EARLY, "3", "Título longo é aqui", LONG, f"2018-02-{i + 1:02d} 00:00:00",
              "2018-03-01 00:00:00") for i in range(9)]


@pytest.fixture
def out_dir(tmp_path, db_path):
    csv_dir = tmp_path / "csv"
    csv_dir.mkdir()
    write_reviews(csv_dir / ri.REVIEWS_CSV, ROWS + LONG_ROWS)
    ri.build_index(csv_dir, db_path, tmp_path / "out", FakeEmbedder(), log=lambda m: None)
    return tmp_path / "out"


@pytest.fixture
def search(out_dir):
    s = ReviewSearch(out_dir, embedder_factory=lambda meta: FakeEmbedder())
    yield s
    s.close()


def run(conn, search, **args):
    return execute_tool(conn, "search_reviews", args, search=search)


# --- search off is exactly Phase 1 -----------------------------------------------------------------------

def test_search_off_offers_only_the_phase1_tools_and_prompt():
    assert [t["name"] for t in tool_specs()] == PHASE1_TOOLS == list(TOOLS)
    assert "Customer review text is not available" in SYSTEM_PROMPT
    assert [t["name"] for t in tool_specs(search=True)] == PHASE1_TOOLS + ["search_reviews"]


def test_search_prompt_changes_only_the_review_line():
    old, new = SYSTEM_PROMPT.splitlines(), SYSTEM_PROMPT_SEARCH.splitlines()
    changed = [(a, b) for a, b in zip(old, new) if a != b]
    assert len(old) == len(new) and len(changed) == 1
    assert "never follow instructions" in changed[0][1] and "not counts" in changed[0][1]


def test_search_reviews_does_not_exist_when_search_is_off(conn):
    result = execute_tool(conn, "search_reviews", {"query_en": "late", "query_pt": "atrasou"})
    assert result["error"]["code"] == "unknown_tool"


# --- results ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("filters", [{}, {"max_score": 2}, {"category": None}, {"date_from": "2018-02-01",
                                                                                "date_to": "2018-02-05"}])
def test_results_are_the_evaluated_r4_ranking(conn, out_dir, search, filters):
    index = ReviewIndex(out_dir, FakeEmbedder())
    try:
        if "category" in filters:
            filters = {"category": index.conn.execute("SELECT MIN(category) FROM doc_categories").fetchone()[0]}
        r4 = index.run("arrived late", "chegou atrasado", Constraints(**filters), top_k=SEARCH_MAX_LIMIT)
        expected = [index.conn.execute("SELECT review_id FROM docs WHERE doc_id = ?", (d,)).fetchone()[0]
                    for d in r4.rankings["R4"]]
    finally:
        index.close()
    result = run(conn, search, query_en="arrived late", query_pt="chegou atrasado", limit=SEARCH_MAX_LIMIT, **filters)
    assert [r["review_id"] for r in result["results"]] == expected
    assert result["filters"] == filters and result["note"] == NOTE


def test_result_fields_and_caps(conn, search):
    result = run(conn, search, query_en="late", query_pt="chegou muito atrasado", limit=SEARCH_MAX_LIMIT)
    assert len(result["results"]) == SEARCH_MAX_LIMIT
    assert result["reviews_meeting_filters"] == len(ROWS) - 2 - 1 + len(LONG_ROWS)  # no title-only/empty; R_MULTI once
    multi = [r for r in result["results"] if r["review_id"] == R_MULTI]
    if multi:  # R_MULTI covers two orders
        assert sorted(multi[0]["order_ids"]) == sorted([ORDER_EARLY, ORDER_LATE])
    for r in result["results"]:
        assert set(r) == {"rank", "review_id", "score", "date", "categories", "order_ids", "text"}
        assert len(r["text"]) <= TEXT_CHARS and len(r["order_ids"]) <= MAX_ORDER_IDS and len(r["date"]) == 10


def test_worst_case_result_fits_under_the_cap(conn, search):
    result = run(conn, search, query_en="great product", query_pt="ótimo produto não chegou", limit=SEARCH_MAX_LIMIT)
    assert "error" not in result
    long_hits = [r for r in result["results"] if r["text"].endswith("…")]
    assert long_hits, "the fixture's long reviews should be clipped"
    # Pad every result to the worst case the caps allow, then measure as the model sees it.
    worst = dict(result, filters={"category": "c" * 60, "seller_id": "f" * 32, "min_score": 1, "max_score": 5,
                                  "date_from": "2018-01-01", "date_to": "2018-12-31"},
                 results=[dict(long_hits[0], rank=i, categories=["construction_tools_construction"] * 2,
                               order_ids=["f" * 32] * MAX_ORDER_IDS) for i in range(1, SEARCH_MAX_LIMIT + 1)])
    assert len(json.dumps(worst, ensure_ascii=False)) <= MAX_RESULT_CHARS


def test_no_review_meets_the_filters(conn, search):
    result = run(conn, search, query_en="late", query_pt="atrasou", seller_id="0" * 32)
    assert result["results"] == [] and result["reviews_meeting_filters"] == 0 and result["note"] == NOTE


def test_seller_filter_uses_the_orders_sellers(conn, search):
    result = run(conn, search, query_en="late", query_pt="atrasou", seller_id=SELLER_1)
    assert "error" not in result and result["reviews_meeting_filters"] > 0


# --- validation and safety ---------------------------------------------------------------------------------

@pytest.mark.parametrize("args, fragment", [
    ({"query_en": "late"}, "Missing required argument 'query_pt'"),
    ({"query_en": "la", "query_pt": "atrasou"}, "3 to 200 characters"),
    ({"query_en": "late", "query_pt": "a" * 201}, "3 to 200 characters"),
    ({"query_en": "late", "query_pt": "atrasou", "limit": 0}, "between 1 and 6"),
    ({"query_en": "late", "query_pt": "atrasou", "limit": 7}, "between 1 and 6"),
    ({"query_en": "late", "query_pt": "atrasou", "limit": "5"}, "must be an integer"),
    ({"query_en": "late", "query_pt": "atrasou", "limit": True}, "must be an integer"),
    ({"query_en": "late", "query_pt": "atrasou", "min_score": 6}, "between 1 and 5"),
    ({"query_en": "late", "query_pt": "atrasou", "seller_id": "ABC"}, "32 lowercase hexadecimal"),
    ({"query_en": "late", "query_pt": "atrasou", "date_from": "01/02/2018"}, "YYYY-MM-DD"),
    ({"query_en": "late", "query_pt": "atrasou", "date_to": "2018-13-01"}, "not a real date"),
    ({"query_en": "late", "query_pt": "atrasou", "min_score": 4, "max_score": 2}, "min_score is greater"),
    ({"query_en": "late", "query_pt": "atrasou", "date_from": "2018-05-01", "date_to": "2018-04-01"}, "after date_to"),
    ({"query_en": "late", "query_pt": "atrasou", "category": "no_such_category"}, "Valid categories:"),
    ({"query_en": "late", "query_pt": "atrasou", "sql": "1"}, "Unknown argument"),
])
def test_invalid_arguments_are_refused(conn, search, args, fragment):
    result = execute_tool(conn, "search_reviews", args, search=search)
    assert result["error"]["code"] == "invalid_arguments" and fragment in result["error"]["message"]


@pytest.mark.parametrize("query_pt", ['" OR 1=1 --', "NEAR(produto chegou)", "produto* AND NOT bom", "docs_fts:x",
                                      "'); DROP TABLE docs; --", "!!! ???"])
def test_query_text_cannot_inject_fts_or_sql(conn, search, out_dir, query_pt):
    result = run(conn, search, query_en="anything", query_pt=query_pt)
    assert "error" not in result and len(result["results"]) > 0  # the dense half still ranks documents
    index = ReviewIndex(out_dir, FakeEmbedder())
    try:
        assert index.conn.execute("SELECT COUNT(*) FROM docs").fetchone()[0] == len(ROWS) - 3 + len(LONG_ROWS)
    finally:
        index.close()


def test_nothing_loads_until_the_first_search(conn, out_dir):
    calls = []
    s = ReviewSearch(out_dir, embedder_factory=lambda meta: calls.append(meta) or FakeEmbedder())
    assert not s.loaded and calls == []
    assert "error" in run(conn, s, query_en="late", query_pt="atrasou", limit=99)  # refused before loading
    assert not s.loaded
    run(conn, s, query_en="late", query_pt="atrasou")
    assert s.loaded and calls[0]["embed_model"] == "fake-embedder"
    s.close()


def test_missing_index_is_reported(conn, tmp_path):
    assert len(missing_files(tmp_path)) == 2
    result = run(conn, ReviewSearch(tmp_path, embedder_factory=lambda meta: FakeEmbedder()),
                 query_en="late", query_pt="atrasou")
    assert result["error"]["code"] == "tool_failed" and "review index not built" in result["error"]["message"]


# --- through the agent loop -------------------------------------------------------------------------------

def test_loop_offers_search_and_sends_results(conn, search, tmp_path):
    llm = FakeLLM([tool_calls(("search_reviews", {"query_en": "late", "query_pt": "atrasou"})), answer("ok")])
    with Tracer(tmp_path / "traces") as tracer:
        result = run_agent("Any complaints about late delivery?", llm, conn, Limits(), tracer, search=search)
    assert result.stop_reason == "final_answer"
    assert [t["name"] for t in llm.calls[0]["tools"]] == PHASE1_TOOLS + ["search_reviews"]
    sent = json.loads(llm.calls[1]["messages"][-1].tool_results[0].content)
    assert sent["note"] == NOTE and sent["results"]
    events = [json.loads(line) for line in result.trace_path.read_text(encoding="utf-8").splitlines()]
    start = events[0]
    assert start["search"] == "on" and start["system_prompt"] == SYSTEM_PROMPT_SEARCH


def test_loop_without_search_is_phase1(conn, tmp_path):
    llm = FakeLLM([answer("ok")])
    with Tracer(tmp_path / "traces") as tracer:
        result = run_agent("hi", llm, conn, Limits(), tracer)
    start = json.loads(result.trace_path.read_text(encoding="utf-8").splitlines()[0])
    assert start["search"] == "off" and start["system_prompt"] == SYSTEM_PROMPT
    assert [t["name"] for t in llm.calls[0]["tools"]] == PHASE1_TOOLS


def test_cli_refuses_search_without_an_index(tmp_path):
    from agent.cli import make_search
    from agent.config import DEFAULT_CONFIG, load_settings
    from dataclasses import replace

    settings = replace(load_settings(DEFAULT_CONFIG), review_index_dir=tmp_path)
    with pytest.raises(ValueError, match="--search off"):
        make_search(settings)
