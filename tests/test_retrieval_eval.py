"""Offline tests for Phase 2 scoring, on small made-up inputs with hand-worked answers."""

import pytest

from agent.retrieval_eval import UnjudgedError, doc_labels, percentile, score_query, summarize

SHEET = [
    {"item_id": "P1", "query_id": "r01", "label": "yes"},
    {"item_id": "P2", "query_id": "r01", "label": "no"},
    {"item_id": "P3", "query_id": "r01", "label": "unclear"},
    {"item_id": "P4", "query_id": "r02", "label": "yes"},
]
KEY = [
    {"item_id": "P1", "query_id": "r01", "doc_ids": "10;11"},  # one text, two documents
    {"item_id": "P2", "query_id": "r01", "doc_ids": "20"},
    {"item_id": "P3", "query_id": "r01", "doc_ids": "30"},
    {"item_id": "P4", "query_id": "r02", "doc_ids": "10"},  # same document, other query, own label
]


def test_labels_apply_to_every_copy_of_a_text_and_stay_per_query():
    labels = doc_labels(SHEET, KEY)
    assert labels[("r01", 10)] == labels[("r01", 11)] == "yes"
    assert labels[("r01", 20)] == "no" and labels[("r02", 10)] == "yes"
    assert ("r02", 20) not in labels


def test_blank_label_or_mismatched_query_stops():
    with pytest.raises(UnjudgedError):
        doc_labels([dict(SHEET[0], label="")] + SHEET[1:], KEY)
    with pytest.raises(ValueError):
        doc_labels([dict(SHEET[0], query_id="r09")] + SHEET[1:], KEY)


def test_first_relevant_rank_strict_and_lenient():
    labels = doc_labels(SHEET, KEY)
    s = score_query("r01", "R0", [20, 30, 11, 10], labels, None, ("yes",))
    assert (s.first_relevant, s.relevant_in_top10, s.unclear_in_top10) == (3, 2, 1)
    assert s.hit(5) and not s.hit(1) and s.rr == pytest.approx(1 / 3)
    lenient = score_query("r01", "R0", [20, 30, 11, 10], labels, None, ("yes", "unclear"))
    assert lenient.first_relevant == 2


def test_document_failing_constraints_is_never_relevant():
    labels = doc_labels(SHEET, KEY)
    s = score_query("r01", "R4", [10, 20, 11], labels, meets={11}, relevant_labels=("yes",))
    assert (s.first_relevant, s.relevant_in_top10, s.failed_constraints_in_top10) == (3, 1, 2)


def test_no_relevant_and_only_top_k_counted():
    labels = doc_labels(SHEET, KEY)
    assert score_query("r01", "R1", [20, 30], labels, None, ("yes",)).rr == 0.0
    s = score_query("r01", "R1", [20, 10], labels, None, ("yes",), top_k=1)
    assert s.first_relevant is None and s.returned == 1


def test_unjudged_ranked_document_stops():
    with pytest.raises(UnjudgedError):
        score_query("r01", "R0", [20, 999], doc_labels(SHEET, KEY), None, ("yes",))


def test_summarize_counts_and_mrr():
    labels = doc_labels(SHEET, KEY)
    scores = [score_query("r01", "R0", ranked, labels, None, ("yes",))
              for ranked in ([10], [20, 10], [20, 20, 20, 20, 20, 10], [20])]
    m = summarize(scores)
    assert (m["queries"], m["hit@1"], m["hit@5"], m["hit@10"]) == (4, 1, 2, 3)
    assert m["mrr@10"] == pytest.approx((1 + 1 / 2 + 1 / 6 + 0) / 4)


def test_percentile_is_linear_interpolation():
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile(list(range(1, 26)), 95) == pytest.approx(23.8)
