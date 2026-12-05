"""Offline tests for the terminal labeling tool (runs on a temporary copy, never the real sheet)."""

import builtins
import csv
import importlib.util

from agent.config import ROOT
from agent.pool import SHEET_COLUMNS

spec = importlib.util.spec_from_file_location("label_pool", ROOT / "scripts" / "label_pool.py")
lp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lp)


def test_parse():
    assert lp.parse("y") == ("label", "yes", "")
    assert lp.parse(" N  ") == ("label", "no", "")
    assert lp.parse("u translation disagrees") == ("label", "unclear", "translation disagrees")
    assert lp.parse("b")[0] == "back" and lp.parse("q")[0] == "quit" and lp.parse("?")[0] == "help"
    assert lp.parse("")[0] == "invalid" and lp.parse("yes please")[0] == "invalid"


def make_sheet(path, n=3):
    rows = [{"item_id": f"P1000{i}", "query_id": "r01", "query_en": "broken", "title_pt": "",
             "message_pt": f"Quebrou {i} não", "text_en": f"It broke {i}", "label": "", "note": ""} for i in range(n)]
    lp.save(rows, path)
    return rows


def run(monkeypatch, path, answers, *args):
    monkeypatch.setattr(lp, "SHEET", path)
    feed = iter(answers)
    monkeypatch.setattr(builtins, "input", lambda prompt="": next(feed))
    return lp.main(list(args))


def read(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_session_saves_each_answer_and_resumes(tmp_path, monkeypatch, capsys):
    real = ROOT / "retrieval" / "labels" / "pool_sheet.csv"
    before = real.read_bytes() if real.exists() else None
    try:
        _session(tmp_path, monkeypatch, capsys)
    finally:
        assert (real.read_bytes() if real.exists() else None) == before, "the real sheet must never be touched"
        assert not real.with_suffix(".tmp").exists()


def _session(tmp_path, monkeypatch, capsys):
    path = tmp_path / "pool_sheet.csv"
    make_sheet(path)
    run(monkeypatch, path, ["x", "y", "b", "n wrong order", "q"])  # invalid, label, back, relabel, quit
    rows = read(path)
    assert list(rows[0]) == SHEET_COLUMNS
    assert [(r["label"], r["note"]) for r in rows] == [("no", "wrong order"), ("", ""), ("", "")]
    assert rows[0]["message_pt"] == "Quebrou 0 não"  # text kept intact
    run(monkeypatch, path, ["u", "y"])  # resumes at the first unlabeled item
    assert [r["label"] for r in read(path)] == ["no", "unclear", "yes"]
    assert "All 3 items are labeled" in (run(monkeypatch, path, []) or capsys.readouterr().out)


def test_revise_only_unclear_items(tmp_path, monkeypatch):
    real = ROOT / "retrieval" / "labels" / "pool_sheet.csv"
    before = real.read_bytes() if real.exists() else None
    path = tmp_path / "pool_sheet.csv"
    rows = make_sheet(path, n=4)
    for r, label in zip(rows, ["unclear", "no", "unclear", ""]):
        r["label"] = label
    lp.save(rows, path)
    run(monkeypatch, path, ["y", ""], "--label", "u")  # change the first unclear; Enter keeps the second
    assert [r["label"] for r in read(path)] == ["yes", "no", "unclear", ""]
    run(monkeypatch, path, ["n"], "--query", "r01", "--label", "unclear")
    assert [r["label"] for r in read(path)] == ["yes", "no", "no", ""]
    assert (real.read_bytes() if real.exists() else None) == before
