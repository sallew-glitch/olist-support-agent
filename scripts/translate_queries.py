"""Translate the Phase 2 queries to Brazilian Portuguese with Claude Haiku (used by rungs R3-R5).

Usage:
    python scripts/translate_queries.py          # preview: number of calls and worst-case cost, no API calls
    python scripts/translate_queries.py --yes    # translate (one call per query, so per-query latency is real)

Writes retrieval/queries_pt.csv (query_id, query_en, query_pt) and retrieval/queries_pt_meta.json (model,
request parameters, prompt, per-call tokens/latency/cost). Never overwrites them unless --force: the
protocol freezes the translations before the first retrieval run. Stops if the estimated spend would pass
--max-cost. The API key is read from the environment or .env and never printed.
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
from agent.translate import MAX_TOKENS, QUERY_SYSTEM, records_as_dicts, summarize, translate_query

MODEL = "claude-haiku-5-5"
QUERIES = ROOT / "retrieval" / "queries.csv"
OUT_CSV = ROOT / "retrieval" / "queries_pt.csv"
OUT_META = ROOT / "retrieval" / "queries_pt_meta.json"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--yes", action="store_true", help="make the API calls")
    parser.add_argument("--force", action="store_true", help="overwrite existing translations")
    parser.add_argument("--max-cost", type=float, default=0.05, help="stop before spend could pass this (USD)")
    args = parser.parse_args(argv)

    with open(QUERIES, encoding="utf-8", newline="") as f:
        queries = list(csv.DictReader(f))
    prices = load_prices(ROOT / "prices.toml")
    price = prices[MODEL]
    worst_per_call = (500 * price["input_per_mtok"] + MAX_TOKENS * price["output_per_mtok"]) / 1e6
    print(f"{len(queries)} queries -> {len(queries)} calls to {MODEL}; worst case "
          f"${worst_per_call * len(queries):.4f} (if every reply hit {MAX_TOKENS} output tokens)")
    if (OUT_CSV.exists() or OUT_META.exists()) and not args.force:
        print(f"{OUT_CSV.relative_to(ROOT)} already exists; not overwriting (use --force).")
        return 1
    if not args.yes:
        print("Preview only. Re-run with --yes to translate.")
        return 0

    load_dotenv(ROOT / ".env")
    settings = load_settings(model=MODEL)
    llm = make_client(settings.provider, MODEL, settings.provider_options)
    rows, records, spent = [], [], 0.0
    for q in queries:
        if spent + worst_per_call > args.max_cost:
            print(f"STOP: the next call could take spend past ${args.max_cost:.2f} (spent ${spent:.4f}). Nothing written.")
            return 1
        query_pt, record = translate_query(llm, q["query_en"], prices, q["query_id"])
        spent += record.estimated_cost_usd or worst_per_call
        records.append(record)
        rows.append({"query_id": q["query_id"], "query_en": q["query_en"], "query_pt": query_pt})
        print(f"{q['query_id']}: {q['query_en']}  ->  {query_pt}")

    with open(OUT_CSV, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["query_id", "query_en", "query_pt"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    meta = {"model": MODEL, "request_params": llm.request_params(), "system_prompt": QUERY_SYSTEM,
            "max_tokens": MAX_TOKENS, "translated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "summary": summarize(records), "calls": records_as_dicts(records)}
    OUT_META.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    s = meta["summary"]
    print(f"\n{s['calls']} calls, {s['input_tokens']} input + {s['output_tokens']} output tokens, "
          f"estimated ${s['estimated_cost_usd']}, retries {s['retries']}, p50 latency {s['latency_ms_p50']} ms")
    return 0


if __name__ == "__main__":
    sys.exit(main())
