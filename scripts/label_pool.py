"""Label the Phase 2 pool in the terminal, one item at a time. Saves after every answer; quit and resume any time.

Usage:
    python scripts/label_pool.py              # starts at the first unlabeled item
    python scripts/label_pool.py --review     # walk through every item, including labeled ones

Shows only what retrieval/labels/pool_sheet.csv shows: the English query, the Portuguese review and its English
translation. Never reads the key or the rankings. Keys at the prompt:
    y   relevant            n   not relevant          u   unclear
    y <note> / n <note> / u <note>   label with a note (e.g. "u translation and original disagree")
    b   back one item       s   skip for now          q   save and quit          ?   show the rule
The rule (retrieval/PROTOCOL.md): yes = the review states or clearly describes the situation the query asks about,
for the reviewer's own order (both parts of a two-part query must hold). no = it does not, including
hypotheticals, questions and the opposite. unclear = you cannot decide. Judge the Portuguese where the
translation seems to disagree, and say so in a note.
"""

import argparse
import csv
import os
import sys
from pathlib import Path

try:
    import agent  # noqa: F401
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent.config import ROOT
from agent.experiment import read_csv  # reads UTF-8 or an Excel re-save (Windows-1252, tab-separated)
from agent.pool import SHEET_COLUMNS

SHEET = ROOT / "retrieval" / "labels" / "pool_sheet.csv"
LABELS = {"y": "yes", "n": "no", "u": "unclear"}
RULE = __doc__[__doc__.index("The rule"):].strip()


def parse(answer: str) -> tuple[str, str | None, str]:
    """('label', label, note) | ('back'|'skip'|'quit'|'help'|'invalid', None, '')."""
    text = answer.strip()
    if not text:
        return "invalid", None, ""
    head, _, rest = text.partition(" ")
    head = head.lower()
    if head in LABELS:
        return "label", LABELS[head], rest.strip()
    return {"b": "back", "s": "skip", "q": "quit", "?": "help"}.get(head, "invalid"), None, ""


def save(rows: list[dict], path: Path) -> None:
    """Write all rows to a temporary file, then replace the sheet with it (never a half-written sheet)."""
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SHEET_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def show(rows: list[dict], i: int) -> None:
    r = rows[i]
    in_query = [x for x in rows if x["query_id"] == r["query_id"]]
    pos = next(n for n, x in enumerate(in_query, 1) if x["item_id"] == r["item_id"])
    done = sum(1 for x in rows if x["label"].strip())
    print("\n" + "=" * 72)
    print(f"item {i + 1}/{len(rows)}   ({done} labeled)   query {r['query_id']}: item {pos}/{len(in_query)}")
    print(f"QUERY:  {r['query_en']}")
    print("-" * 72)
    if r["title_pt"]:
        print(f"PT title:  {r['title_pt']}")
    print(f"PT:        {r['message_pt']}")
    print(f"EN:        {r['text_en']}")
    if r["label"].strip():
        print(f"current label: {r['label']}" + (f"  (note: {r['note']})" if r["note"] else ""))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--review", action="store_true", help="visit every item, not only unlabeled ones")
    parser.add_argument("--label", choices=["yes", "no", "unclear", "y", "n", "u"],
                        help="visit only items that already have this label (to revise them)")
    parser.add_argument("--query", help="visit only this query's items, e.g. r01")
    args = parser.parse_args(argv)
    only_label = LABELS.get(args.label, args.label)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    sheet = SHEET  # read at call time, so tests can point it at a temporary copy
    rows = read_csv(sheet)
    if [c for c in SHEET_COLUMNS if c not in rows[0]]:
        sys.exit(f"STOP: {sheet} is missing columns; expected {SHEET_COLUMNS}")
    def wanted(r) -> bool:
        if args.query and r["query_id"] != args.query:
            return False
        if only_label:
            return r["label"].strip() == only_label
        return args.review or not r["label"].strip()

    todo = [i for i, r in enumerate(rows) if wanted(r)]
    if not todo:
        print("Nothing to visit with these options." if (only_label or args.query) else
              f"All {len(rows)} items are labeled. Use --review to go through them again.")
        return 0
    print(f"{len(todo)} items to visit. Keys: y / n / u (optionally followed by a note), Enter keeps the current "
          f"label, b back, s skip, q quit, ? rule")

    pos = 0
    while 0 <= pos < len(todo):
        i = todo[pos]
        show(rows, i)
        answer = input("label> ")
        action, label, note = parse(answer)
        if action == "label":
            old = rows[i]["label"], rows[i]["note"]
            rows[i]["label"], rows[i]["note"] = label, note
            try:
                save(rows, sheet)
            except PermissionError:
                rows[i]["label"], rows[i]["note"] = old
                print(f"\nCould not save: {sheet.name} is locked, probably open in Excel. Close it and run again.")
                return 1
            pos += 1
        elif action == "skip" or (not answer.strip() and rows[i]["label"].strip()):
            pos += 1  # s, or Enter on an already-labeled item: keep it as it is
        elif action == "back":
            pos = max(0, pos - 1)
        elif action == "help":
            print("\n" + RULE)
        elif action == "quit":
            break
        else:
            print("Type y, n or u (optionally with a note), or b, s, q, ?")
    left = sum(1 for r in rows if not r["label"].strip())
    print(f"\nSaved. {len(rows) - left}/{len(rows)} labeled, {left} to go.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
