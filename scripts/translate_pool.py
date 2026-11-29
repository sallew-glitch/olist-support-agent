"""Add English translations (Claude Haiku) to the labeling pool sheet, as a reading aid for the labeler.

Usage:
    python scripts/translate_pool.py              # preview: distinct texts, calls, estimated cost; no API calls
    python scripts/translate_pool.py --yes        # translate and fill text_en in retrieval/labels/pool_sheet.csv

Each distinct review text is translated once (batches of --batch texts per call, JSON in and out, ids checked).
Finished batches are cached in retrieval/labels/translations.csv, so a rerun resumes without paying twice.
Stops before any call that could take spend past --max-cost. Refuses to touch a sheet that already has
labels. No model judges relevance; the translation is only shown next to the original.
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

try:
    import agent  # noqa: F401
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent.config import ROOT, load_dotenv, load_settings
from agent.cost import load_prices
from agent.llm import make_client
from agent.pool import SHEET_COLUMNS, text_hash, unique_texts
from agent.translate import POOL_SYSTEM, records_as_dicts, summarize, translate_batch

MODEL = "claude-haiku-5-5"
LABELS = ROOT / "retrieval" / "labels"
SHEET = LABELS / "pool_sheet.csv"
CACHE = LABELS / "translations.csv"
META = LABELS / "translations_meta.json"


def read_rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def estimate(batches: list[dict[str, str]], price: dict) -> tuple[int, int, float]:
    """Rough token estimate: ~3.5 characters per token; English output about the size of the input;
    plus the system prompt and JSON overhead per call; output doubled to allow for thinking tokens."""
    system_tokens = len(POOL_SYSTEM) // 4 + 20
    tin = sum(system_tokens + len(json.dumps(b, ensure_ascii=False)) // 3 for b in batches)
    tout = sum(2 * (len(json.dumps(b, ensure_ascii=False)) // 3) for b in batches)
    return tin, tout, (tin * price["input_per_mtok"] + tout * price["output_per_mtok"]) / 1e6


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--yes", action="store_true", help="make the API calls")
    parser.add_argument("--batch", type=int, default=20)
    parser.add_argument("--max-cost", type=float, default=0.25, help="stop before spend could pass this (USD)")
    args = parser.parse_args(argv)

    sheet = read_rows(SHEET)
    if any(r["label"].strip() for r in sheet):
        sys.exit("STOP: the sheet already has labels; not modifying it.")
    texts = unique_texts(sheet)
    cache = {r["text_hash"]: r["text_en"] for r in read_rows(CACHE)} if CACHE.exists() else {}
    todo = {h: t for h, t in texts.items() if h not in cache}
    ids = sorted(todo)
    batches = [{h: todo[h] for h in ids[i:i + args.batch]} for i in range(0, len(ids), args.batch)]
    price = load_prices(ROOT / "prices.toml")[MODEL]
    tin, tout, cost = estimate(batches, price)
    print(f"{len(sheet)} sheet rows, {len(texts)} distinct texts ({len(cache)} already translated), "
          f"{len(batches)} calls to {MODEL} of up to {args.batch} texts")
    print(f"estimate: ~{tin} input + ~{tout} output tokens, about ${cost:.4f}")
    if not args.yes:
        print("Preview only. Re-run with --yes to translate.")
        return 0

    load_dotenv(ROOT / ".env")
    settings = load_settings(model=MODEL)
    llm = make_client(settings.provider, MODEL, settings.provider_options)
    prices = load_prices(ROOT / "prices.toml")
    records, spent = [], 0.0
    new_cache = not CACHE.exists()
    with open(CACHE, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["text_hash", "text_en"], lineterminator="\n")
        if new_cache:
            writer.writeheader()
        for n, batch in enumerate(batches, 1):
            _, _, worst = estimate([batch], price)
            if spent + 3 * worst > args.max_cost:
                print(f"STOP: the next call could take spend past ${args.max_cost:.2f} (spent ${spent:.4f}).")
                break
            out, record = translate_batch(llm, batch, prices, f"batch {n}")
            records.append(record)
            spent += record.estimated_cost_usd or 3 * worst
            for h, en in out.items():
                writer.writerow({"text_hash": h, "text_en": en})
                cache[h] = en
            f.flush()
            print(f"batch {n}/{len(batches)}: {len(out)} texts, ${record.estimated_cost_usd:.5f}")

    missing = [r for r in sheet if text_hash(r["title_pt"], r["message_pt"]) not in cache]
    for r in sheet:
        r["text_en"] = cache.get(text_hash(r["title_pt"], r["message_pt"]), "")
    with open(SHEET, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SHEET_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(sheet)

    previous = json.loads(META.read_text(encoding="utf-8")) if META.exists() else {"calls": []}
    all_calls = previous["calls"] + records_as_dicts(records)
    meta = {"model": MODEL, "request_params": llm.request_params(), "system_prompt": POOL_SYSTEM,
            "batch_size": args.batch, "updated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "this_run": summarize(records), "calls": all_calls}
    META.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    s = meta["this_run"]
    print(f"\nthis run: {s['calls']} calls, {s['input_tokens']} input + {s['output_tokens']} output tokens, "
          f"estimated ${s['estimated_cost_usd']}, retries {s['retries']}")
    print("sheet rows still without a translation:", len(missing))
    return 0 if not missing else 1


if __name__ == "__main__":
    sys.exit(main())
