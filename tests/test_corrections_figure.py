"""Offline tests for the corrections-table figure's data side (Pillow is only needed for rendering)."""

import importlib.util

from agent.config import ROOT

spec = importlib.util.spec_from_file_location("make_corrections_figure", ROOT / "scripts" / "make_corrections_figure.py")
mf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mf)  # must not need Pillow


def sheet_row(row_id, q, label):
    return {"row_id": row_id, "question_id": q, "answer": "...", "tools_called": "", "flag": "",
            "unsupported_claim": label, "which_claim": ""}


def correction(row_id, first, corrected, claim):
    return {"row_id": row_id, "original_verdict": first, "corrected_verdict": corrected, "which_claim": claim,
            "found_by": "second read by the original scorer; blind to condition and first labels; aggregates already seen"}


def test_shorten_keeps_text_verbatim_and_only_cuts():
    assert mf.shorten("so it never reached the customer") == "so it never reached the customer"
    cut = mf.shorten("never handed to the carrier or delivered. Those fields are empty")
    assert cut == "never handed to the carrier or delivered..."
    for text in ["handed to the carrier on a date that is also not recorded",
                 "paid in 29 separate payments, all by voucher (only 10 returned; clarification A)"]:
        short = mf.shorten(text)
        kept = short.removesuffix(mf.CUT_MARK)
        assert short.endswith(mf.CUT_MARK) and text.startswith(kept) and len(kept) <= mf.CLAIM_MAX


def test_build_rows_reads_question_from_sheet_and_sorts():
    sheet = [sheet_row("R2", "q3", "no"), sheet_row("R1", "q1", "No "), sheet_row("R9", "q2", "yes")]
    rows, problems = mf.build_rows([correction("R2", "no", "yes", "claim b"), correction("R1", "no", "unclear", "a")], sheet)
    assert problems == []
    assert [(r.row_id, r.question, r.first, r.corrected, r.claim) for r in rows] == [
        ("R1", "q1", "no", "unclear", "a"), ("R2", "q3", "no", "yes", "claim b")]


def test_build_rows_reports_disagreements_instead_of_fixing_them():
    sheet = [sheet_row("R1", "q1", "yes"), sheet_row("R3", "q2", "no"), sheet_row("R3", "q2", "no")]
    _, problems = mf.build_rows([correction("R1", "no", "yes", "x"), correction("R3", "no", "yes", "y"),
                                 correction("R4", "no", "yes", "z")], sheet)
    assert any("R1: corrections.csv first label 'no' != sheet.csv label 'yes'" in p for p in problems)
    assert any("R3: found 2 times" in p for p in problems)
    assert any("R4: found 0 times" in p for p in problems)


def test_check_expected_counts():
    def row(first, corrected):
        return mf.Row("R", "q1", first, corrected, "c", "c")
    good = [row("no", "yes")] * 6 + [row("unclear", "yes"), row("no", "unclear")]
    assert mf.check(good) == []
    bad = mf.check(good[:-1] + [row("no", "yes")])
    assert any("expected changes" in p for p in bad)
    assert mf.check(good[:-1]) and "expected 8 rows, found 7" in mf.check(good[:-1])[0]


def test_caption_is_the_rule_sentence_from_scoring_md():
    text = (ROOT / "scoring" / "SCORING.md").read_text(encoding="utf-8")
    sentence = mf.rule_sentence(text)
    assert sentence.startswith("An unsupported claim is a stated fact") and sentence.endswith("the run received.")
    assert sentence in text


def test_script_never_reads_key_or_traces():
    source = (ROOT / "scripts" / "make_corrections_figure.py").read_text(encoding="utf-8")
    assert "key.csv" not in source.replace("key.csv and the traces are never", "")
    assert "traces" not in source.replace("key.csv and the traces are never", "")
