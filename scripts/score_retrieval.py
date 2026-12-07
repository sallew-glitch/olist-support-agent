"""Score every retrieval rung against the hand labels, as retrieval/PROTOCOL.md ("Metrics") defines it.

Usage:
    python scripts/score_retrieval.py                   # run 2026-11-30
    python scripts/score_retrieval.py --run 2026-11-30 --force

No model calls and no paid APIs. Reads the labels, the key and the run's rankings and latency, and checks
each ranked document's metadata constraints against data/reviews.db (opened read-only, parameterized SQL).

Writes (never overwrites unless --force) to retrieval/results/<run>/:
    metrics.csv     variant (strict | lenient) x subset (all | unfiltered | filtered) x rung:
                    hit@1/5/10 as counts and rates, MRR@10
    per_query.csv   one row per query and rung: first relevant rank (strict and lenient), relevant,
                    unclear and constraint-failing documents in the top 10
    latency.csv     per rung and subset: p50 and p95 of per-query latency (ms), CPU laptop
strict counts only "yes" as relevant; lenient also counts "unclear". A document that fails the query's
constraints is never relevant.
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

try:
    import agent  # noqa: F401
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent.config import ROOT
from agent.db import connect_readonly
from agent.experiment import read_csv
from agent.retrieval import RUNG_NAMES, RUNGS, Constraints
from agent.retrieval_eval import CUTOFFS, VARIANTS, doc_labels, percentile, score_query, summarize
from agent.review_index import INDEX_DB

SUBSETS = ("all", "unfiltered", "filtered")


def write(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", default="2026-11-30")
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    run_dir = ROOT / "retrieval" / "runs" / args.run
    out_dir = ROOT / "retrieval" / "results" / args.run
    outputs = [out_dir / n for n in ("metrics.csv", "per_query.csv", "latency.csv")]
    if any(p.exists() for p in outputs) and not args.force:
        sys.exit(f"STOP: {out_dir.relative_to(ROOT)} already has results; refusing to overwrite (use --force).")

    queries = read_csv(ROOT / "retrieval" / "queries.csv")
    labels = doc_labels(read_csv(ROOT / "retrieval" / "labels" / "pool_sheet.csv"),
                        read_csv(ROOT / "retrieval" / "labels" / "pool_key.csv"))
    meta = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
    top_k = meta["top_k"]

    ranked: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    for r in read_csv(run_dir / "rankings.csv"):
        ranked[(r["query_id"], r["rung"])].append((int(r["rank"]), int(r["doc_id"])))
    ranked = {k: [d for _, d in sorted(v)] for k, v in ranked.items()}

    # Constraints, checked by script against the index database. The candidate counts must match the run's.
    meets: dict[str, set[int] | None] = {}
    con = connect_readonly(args.data / INDEX_DB)
    try:
        for q in queries:
            c = Constraints.from_row(q)
            if not c.active:
                meets[q["query_id"]] = None
                continue
            sql, params = c.sql()
            meets[q["query_id"]] = {row[0] for row in con.execute(sql, params)}
            expected = meta["constraint_candidates"][q["query_id"]]["meet_constraints"]
            if len(meets[q["query_id"]]) != expected:
                sys.exit(f"STOP: {q['query_id']} has {len(meets[q['query_id']])} documents meeting its constraints; "
                         f"the run recorded {expected}.")
    finally:
        con.close()
    subset_of = {q["query_id"]: "unfiltered" if meets[q["query_id"]] is None else "filtered" for q in queries}

    scores = {}  # (variant, query_id, rung) -> QueryScore
    for variant, relevant_labels in VARIANTS.items():
        for q in queries:
            for rung in RUNGS:
                qid = q["query_id"]
                scores[(variant, qid, rung)] = score_query(qid, rung, ranked.get((qid, rung), []), labels,
                                                           meets[qid], relevant_labels, top_k)

    metrics = []
    for variant in VARIANTS:
        for subset in SUBSETS:
            for rung in RUNGS:
                chosen = [s for (v, qid, r), s in scores.items()
                          if v == variant and r == rung and subset in ("all", subset_of[qid])]
                row = {"variant": variant, "subset": subset, "rung": rung, "name": RUNG_NAMES[rung]}
                row.update({k: (round(v, 4) if isinstance(v, float) else v) for k, v in summarize(chosen).items()})
                metrics.append(row)

    per_query = []
    for q in queries:
        for rung in RUNGS:
            s, l = scores[("strict", q["query_id"], rung)], scores[("lenient", q["query_id"], rung)]
            per_query.append({"query_id": q["query_id"], "subset": subset_of[q["query_id"]], "rung": rung,
                              "first_relevant_strict": s.first_relevant or "", "first_relevant_lenient":
                              l.first_relevant or "", "relevant_in_top10": s.relevant_in_top10,
                              "unclear_in_top10": s.unclear_in_top10,
                              "failed_constraints_in_top10": s.failed_constraints_in_top10, "returned": s.returned})

    lat = defaultdict(list)
    for r in read_csv(run_dir / "latency.csv"):
        for subset in ("all", subset_of[r["query_id"]]):
            lat[(subset, r["rung"])].append(float(r["latency_ms"]))
    latency = [{"subset": subset, "rung": rung, "name": RUNG_NAMES[rung], "queries": len(lat[(subset, rung)]),
                "p50_ms": round(percentile(lat[(subset, rung)], 50), 1),
                "p95_ms": round(percentile(lat[(subset, rung)], 95), 1)}
               for subset in SUBSETS for rung in RUNGS]

    out_dir.mkdir(parents=True, exist_ok=True)
    write(outputs[0], metrics)
    write(outputs[1], per_query)
    write(outputs[2], latency)

    n = {s: sum(1 for q in queries if s in ("all", subset_of[q["query_id"]])) for s in SUBSETS}
    for variant in VARIANTS:
        for subset in SUBSETS:
            print(f"\n{variant}, {subset} queries (n = {n[subset]})")
            print(f"{'rung':<14}" + "".join(f"{'hit@' + str(k):>10}" for k in CUTOFFS) + f"{'MRR@10':>9}")
            for m in metrics:
                if m["variant"] == variant and m["subset"] == subset:
                    print(f"{m['rung'] + ' ' + m['name']:<14}" +
                          "".join(f"{m[f'hit@{k}']:>4}/{n[subset]:<2} " + "   " for k in CUTOFFS) + f"{m['mrr@10']:>8.3f}")
    print("\nlatency per query, all 25 (ms):  rung  p50  p95")
    for row in latency:
        if row["subset"] == "all":
            print(f"  {row['rung']} {row['name']:<10} {row['p50_ms']:>8} {row['p95_ms']:>8}")
    print(f"\nwrote {', '.join(str(p.relative_to(ROOT)) for p in outputs)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
