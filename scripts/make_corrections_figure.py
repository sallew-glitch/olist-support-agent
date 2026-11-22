"""Table figure for the write-up: the scored answers whose label changed on the second read.

Usage (needs Pillow; if the project venv lacks it, run with a Python that has it):
    python scripts/make_corrections_figure.py
    python scripts/make_corrections_figure.py --scoring-dir path/to/scoring

Every row id, question, label and claim is read from scoring/corrections.csv and scoring/sheet.csv. The
caption is the "unsupported claim" sentence read from scoring/SCORING.md. key.csv and the traces are never
read, so no model, hint condition, run index or trace file can appear in the figure.

Before drawing, the table is printed and checked: each correction's first label must match sheet.csv, and
the change counts must match EXPECTED_CHANGES. Any difference stops the script without writing anything.

Reads only. Writes scoring/figures/corrections_table.png (1080 x 1350) and corrections_table_alt.txt.
"""

import argparse
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

try:
    import agent  # noqa: F401
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent.config import ROOT
from agent.experiment import normalize_score, read_csv

# What the figure is expected to show; the script stops if the files say otherwise.
EXPECTED_ROWS = 8
EXPECTED_CHANGES = {("no", "yes"): 6, ("unclear", "yes"): 1, ("no", "unclear"): 1}

CLAIM_MAX = 45  # characters of recorded claim text kept before the cut mark
CUT_MARK = "..."
TITLE = "{changed} of {total} labels changed on the second read"
FINE_PRINT = ("Demo on public data, not a production system. "
              "Data: Olist Brazilian E-Commerce (Kaggle), CC BY-NC-SA 4.0.")
RULE_SENTENCE = re.compile(r"An unsupported claim is [^.]*\.")


@dataclass(frozen=True)
class Row:
    row_id: str
    question: str
    first: str
    corrected: str
    claim: str        # shortened for the figure
    claim_full: str   # exactly as recorded in corrections.csv


def shorten(text: str, limit: int = CLAIM_MAX) -> str:
    """The recorded text unchanged if it fits; otherwise cut at a word boundary within `limit` characters,
    with trailing punctuation dropped and CUT_MARK appended. Never rewords."""
    text = text.strip()
    if len(text) <= limit:
        return text
    space = text[:limit + 1].rfind(" ")
    kept = text[:space] if space > 0 else text[:limit]
    return kept.rstrip(" ,;:.-(") + CUT_MARK


def build_rows(corrections: list[dict], sheet: list[dict]) -> tuple[list[Row], list[str]]:
    """Rows in question, then row-id order, plus any inconsistencies between the two files."""
    by_id: dict[str, list[dict]] = {}
    for r in sheet:
        by_id.setdefault(r["row_id"].strip(), []).append(r)
    rows, problems = [], []
    for c in corrections:
        row_id = c["row_id"].strip()
        matches = by_id.get(row_id, [])
        if len(matches) != 1:
            problems.append(f"{row_id}: found {len(matches)} times in sheet.csv (expected once)")
            continue
        first, corrected = normalize_score(c["original_verdict"]), normalize_score(c["corrected_verdict"])
        sheet_label = normalize_score(matches[0]["unsupported_claim"])
        if first != sheet_label:
            problems.append(f"{row_id}: corrections.csv first label {first!r} != sheet.csv label {sheet_label!r}")
        if first == corrected:
            problems.append(f"{row_id}: label did not change ({first!r})")
        claim = (c.get("which_claim") or "").strip()
        if not claim:
            problems.append(f"{row_id}: no claim recorded")
        rows.append(Row(row_id, matches[0]["question_id"].strip(), first, corrected, shorten(claim), claim))
    rows.sort(key=lambda r: (r.question, r.row_id))
    return rows, problems


def check(rows: list[Row], expected_rows: int = EXPECTED_ROWS,
          expected_changes: dict = EXPECTED_CHANGES) -> list[str]:
    problems = []
    if len(rows) != expected_rows:
        problems.append(f"expected {expected_rows} rows, found {len(rows)}")
    changes = Counter((r.first, r.corrected) for r in rows)
    if dict(changes) != expected_changes:
        problems.append(f"expected changes {fmt_changes(expected_changes)}, found {fmt_changes(changes)}")
    return problems


def fmt_changes(changes) -> str:
    return ", ".join(f"{n} {a} -> {b}" for (a, b), n in changes.items())


def rule_sentence(scoring_md: str) -> str | None:
    match = RULE_SENTENCE.search(scoring_md)
    return match.group(0) if match else None


def alt_text(rows: list[Row], total: int) -> str:
    changes = Counter((r.first, r.corrected) for r in rows)
    parts = [f"{n} from {a} to {b}" for (a, b), n in changes.most_common()]
    listed = ", ".join(parts[:-1]) + f" and {parts[-1]}" if len(parts) > 1 else parts[0]
    return (f"A table of the {len(rows)} answers, out of {total} hand-scored agent answers, whose label changed "
            f"on a second read: {listed}. Each row shows a random row id, the question (q1 to q3), the first and "
            f"corrected labels, and the claim that was flagged, shortened from the scoring notes.")


def print_table(rows: list[Row]) -> None:
    print(f"{'row':6} {'q':3} {'first':8} {'corrected':10} claim (as shown | as recorded)")
    for r in rows:
        print(f"{r.row_id:6} {r.question:3} {r.first:8} {r.corrected:10} {r.claim}")
        if r.claim != r.claim_full:
            print(f"{'':30}recorded: {r.claim_full}")


# --- drawing (Pillow is imported only here) -------------------------------------------------------

W, H, MARGIN = 1080, 1350, 72
BG, INK, MUTED, RULE = "#FFFFFF", "#1F2328", "#57606A", "#D0D7DE"
HIGHLIGHT_BG, HIGHLIGHT_INK = "#FFF1C7", "#1F2328"
FONTS = {"regular": "C:/Windows/Fonts/segoeui.ttf", "semibold": "C:/Windows/Fonts/seguisb.ttf",
         "bold": "C:/Windows/Fonts/segoeuib.ttf"}


def render(rows: list[Row], total: int, caption: str, out: Path) -> None:
    from PIL import Image, ImageDraw, ImageFont

    def font(weight, size):
        return ImageFont.truetype(FONTS[weight], size)

    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    width = W - 2 * MARGIN

    def wrap(text, f, max_w):
        lines, line = [], ""
        for word in text.split():
            trial = f"{line} {word}".strip()
            if line and d.textlength(trial, font=f) > max_w:
                lines.append(line)
                line = word
            else:
                line = trial
        return lines + [line] if line else lines

    def balanced(text, f, max_w):
        """Same number of lines as greedy wrapping, but the narrowest width that keeps it, so lines even out."""
        n = len(wrap(text, f, max_w))
        lo, hi = 0.0, float(max_w)
        while hi - lo > 1:
            mid = (lo + hi) / 2
            lo, hi = (lo, mid) if len(wrap(text, f, mid)) <= n else (mid, hi)
        return wrap(text, f, hi)

    def block(text, f, y, color=INK, line_h=None, max_w=width, x=MARGIN):
        line_h = line_h or round(f.size * 1.3)
        for line in balanced(text, f, max_w):
            d.text((x, y), line, font=f, fill=color)
            y += line_h
        return y

    y = MARGIN
    y = block(TITLE.format(changed=len(rows), total=total), font("bold", 60), y, line_h=70) + 30

    # columns: row id | q | first | arrow | corrected | claim
    head_f, cell_f, label_f, claim_f = font("semibold", 26), font("regular", 30), font("bold", 30), font("regular", 27)
    cols = {"row": 0, "q": 118, "first": 176, "arrow": 286, "corrected": 344, "claim": 490}
    claim_w = width - cols["claim"]
    headers = {"row": "Row", "q": "Q", "first": "First", "corrected": "Corrected", "claim": "Claim flagged"}
    for key, text in headers.items():
        d.text((MARGIN + cols[key], y), text, font=head_f, fill=MUTED)
    y += 44
    d.line([(MARGIN, y), (W - MARGIN, y)], fill=INK, width=2)

    pad, lh = 13, 34
    for r in rows:
        claim_lines = balanced(r.claim, claim_f, claim_w)
        row_h = max(len(claim_lines) * lh, 48) + 2 * pad
        mid = y + row_h / 2
        def cell(key, text, f, color=INK):
            d.text((MARGIN + cols[key], mid), text, font=f, fill=color, anchor="lm")
        cell("row", r.row_id, cell_f)
        cell("q", r.question, cell_f)
        cell("first", r.first, cell_f, MUTED)
        cell("arrow", "\u2192", cell_f, MUTED)
        # corrected label: bold text on a tinted pill, so the change reads without colour too
        tw = d.textlength(r.corrected, font=label_f)
        x0 = MARGIN + cols["corrected"] - 12
        d.rounded_rectangle([x0, mid - 24, x0 + tw + 24, mid + 24], radius=10, fill=HIGHLIGHT_BG)
        cell("corrected", r.corrected, label_f, HIGHLIGHT_INK)
        cy = mid - len(claim_lines) * lh / 2
        for line in claim_lines:
            d.text((MARGIN + cols["claim"], cy + lh / 2), line, font=claim_f, fill=INK, anchor="lm")
            cy += lh
        y += row_h
        d.line([(MARGIN, y), (W - MARGIN, y)], fill=RULE, width=1)

    y += 34
    y = block("Scoring rule", font("semibold", 26), y, MUTED, line_h=36) + 2
    y = block(caption, font("regular", 26), y, INK, line_h=36) + 30
    bottom = y
    for sentence in re.split(r"(?<=\.)\s+(?=[A-Z])", FINE_PRINT):  # one sentence per line keeps "CC BY-NC-SA 4.0" whole
        bottom = block(sentence, font("regular", 22), bottom, MUTED, line_h=30)
    if bottom > H - MARGIN + 16:
        sys.exit(f"STOP: content ends at y={bottom}, past the bottom margin ({H - MARGIN}). Nothing written.")
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    print(f"content ends at y={bottom} (limit {H - MARGIN + 16})")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scoring-dir", type=Path, default=ROOT / "scoring")
    args = parser.parse_args(argv)
    scoring = args.scoring_dir

    sheet = read_csv(scoring / "sheet.csv")
    rows, problems = build_rows(read_csv(scoring / "corrections.csv"), sheet)
    print_table(rows)
    problems += check(rows)
    caption = rule_sentence((scoring / "SCORING.md").read_text(encoding="utf-8"))
    if caption is None:
        problems.append("could not find the 'An unsupported claim is ...' sentence in SCORING.md")
    if problems:
        print("\nSTOP: the files disagree with the expected facts. Nothing written.")
        for p in problems:
            print(f"- {p}")
        return 1
    print(f"\nchecks passed: {len(rows)} rows; {fmt_changes(Counter((r.first, r.corrected) for r in rows))}")

    out = scoring / "figures" / "corrections_table.png"
    render(rows, len(sheet), caption, out)
    alt = alt_text(rows, len(sheet))
    (scoring / "figures" / "corrections_table_alt.txt").write_text(alt + "\n", encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}")
    print(f"alt text: {alt}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
