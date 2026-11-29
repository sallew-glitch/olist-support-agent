"""Run every retrieval rung on every Phase 2 query, save the rankings, and build the blind labeling pool.

Usage:
    python scripts/build_pool.py                       # needs retrieval/queries_pt.csv and the built index
    python scripts/build_pool.py --rerank-revision <commit>

No paid API calls (the query translations are read from retrieval/queries_pt.csv). The cross-encoder is
downloaded on first use and pinned to the snapshot it resolves to; both model revisions are recorded.

Writes (never overwrites unless --force):
    retrieval/runs/<run>/rankings.csv   query_id, rung, rank, doc_id, review_id, score (no review text)
    retrieval/runs/<run>/latency.csv    query_id, rung, latency_ms, plus per-component timings
    retrieval/runs/<run>/run_meta.json  models, revisions, settings, constraint candidate counts
    retrieval/labels/pool_sheet.csv     what the labeler sees: item_id, query, review text, empty label
    retrieval/labels/pool_key.csv       item_id -> doc_ids, review_ids (do not open while labeling)
Translations for the sheet are added afterwards by scripts/translate_pool.py.
"""

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

try:
    import agent  # noqa: F401
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent.config import ROOT
from agent.db import connect_readonly
from agent.review_index import INDEX_DB
from agent.pool import KEY_COLUMNS, RANKING_COLUMNS, SHEET_COLUMNS, build_pool, write_rows
from agent.retrieval import (FUSE_DEPTH, RERANK_DEPTH, RERANK_MODEL, RRF_K, RUNG_NAMES, RUNGS, Constraints,
                             CrossEncoderReranker, ReviewIndex)
from agent.review_index import SentenceTransformerEmbedder

POOL_SEED = 20261130
TOP_K = 10


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--run", default=time.strftime("%Y-%m-%d"), help="run folder name under retrieval/runs")
    parser.add_argument("--rerank-revision", default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    queries = read_csv(ROOT / "retrieval" / "queries.csv")
    pt = {r["query_id"]: r for r in read_csv(ROOT / "retrieval" / "queries_pt.csv")}
    missing = [q["query_id"] for q in queries if q["query_id"] not in pt or pt[q["query_id"]]["query_en"] != q["query_en"]]
    if missing:
        sys.exit(f"STOP: no matching Portuguese translation for {missing}. Run scripts/translate_queries.py.")

    run_dir = ROOT / "retrieval" / "runs" / args.run
    outputs = [run_dir / "rankings.csv", run_dir / "latency.csv", run_dir / "run_meta.json",
               ROOT / "retrieval" / "labels" / "pool_sheet.csv", ROOT / "retrieval" / "labels" / "pool_key.csv"]
    existing = [str(p.relative_to(ROOT)) for p in outputs if p.exists()]
    if existing and not args.force:
        sys.exit(f"STOP: {existing} already exist; refusing to overwrite (use --force).")

    with _open_index(args) as index:
        rankings, rank_rows, latency_rows, candidates = {}, [], [], {}
        for q in queries:
            c = Constraints.from_row(q)
            result = index.run(q["query_en"], pt[q["query_id"]]["query_pt"], c, top_k=TOP_K)
            rankings[q["query_id"]] = result.rankings
            if result.candidates:
                candidates[q["query_id"]] = result.candidates
            docs = index.texts([d for ids in result.rankings.values() for d in ids])
            review_ids = dict(index.conn.execute(
                f"SELECT doc_id, review_id FROM docs WHERE doc_id IN ({','.join('?' * len(docs))})", list(docs)))
            for rung in RUNGS:
                scores = result.scores.get(rung, [])
                for rank, doc in enumerate(result.rankings[rung], 1):
                    score = scores[rank - 1] if rank <= len(scores) else ""
                    rank_rows.append({"query_id": q["query_id"], "rung": rung, "rank": rank, "doc_id": doc,
                                      "review_id": review_ids[doc], "score": score})
                latency_rows.append({"query_id": q["query_id"], "rung": rung,
                                     "latency_ms": result.latency_ms[rung],
                                     "components_ms": json.dumps(result.components_ms)})
            counts = {r: len(result.rankings[r]) for r in RUNGS}
            print(f"{q['query_id']}: results per rung {counts}" +
                  (f"; {result.candidates['meet_constraints']} reviews meet the constraints" if result.candidates else ""))

        all_docs = sorted({d for per_q in rankings.values() for ids in per_q.values() for d in ids})
        texts = index.texts(all_docs)
        rid = dict(index.conn.execute(
            f"SELECT doc_id, review_id FROM docs WHERE doc_id IN ({','.join('?' * len(all_docs))})", all_docs))
        docs = {d: (rid[d], texts[d][0], texts[d][1]) for d in all_docs}
        sheet, key = build_pool(rankings, {q["query_id"]: q["query_en"] for q in queries}, docs,
                                random.Random(POOL_SEED))

        meta = {
            "run": args.run, "run_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "rungs": RUNG_NAMES, "top_k": TOP_K, "rrf_k": RRF_K, "fuse_depth": FUSE_DEPTH,
            "rerank_depth": RERANK_DEPTH,
            "embed_model": index.embedder.name, "embed_model_revision": index.embedder.revision,
            "rerank_model": index.reranker.name, "rerank_model_revision": index.reranker.revision,
            "rerank_query": "Portuguese translation (query_pt)",
            "index_meta": index.meta, "constraint_candidates": candidates,
            "pool": {"items": len(sheet), "seed": POOL_SEED,
                     "items_per_query": {qid: sum(1 for r in sheet if r["query_id"] == qid) for qid in rankings},
                     "distinct_texts": len({k["text_hash"] for k in key})},
        }

    write_rows(run_dir / "rankings.csv", RANKING_COLUMNS, rank_rows, args.force)
    write_rows(run_dir / "latency.csv", ["query_id", "rung", "latency_ms", "components_ms"], latency_rows, args.force)
    (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_rows(ROOT / "retrieval" / "labels" / "pool_sheet.csv", SHEET_COLUMNS, sheet, args.force)
    write_rows(ROOT / "retrieval" / "labels" / "pool_key.csv", KEY_COLUMNS, key, args.force)
    p = meta["pool"]
    print(f"\npool: {p['items']} items to label across {len(rankings)} queries "
          f"({p['distinct_texts']} distinct texts to translate)")
    return 0


class _open_index:
    """Context manager: load the embedder pinned to the index's revision, the reranker, and the index."""

    def __init__(self, args):
        self.args = args

    def __enter__(self) -> ReviewIndex:
        con = connect_readonly(self.args.data / INDEX_DB)
        meta = {k: json.loads(v) for k, v in con.execute("SELECT key, value FROM meta")}
        con.close()
        embedder = SentenceTransformerEmbedder(meta["embed_model"], meta["embed_model_revision"])
        reranker = CrossEncoderReranker(RERANK_MODEL, self.args.rerank_revision)
        print(f"embedder {embedder.name}@{embedder.revision}; reranker {reranker.name}@{reranker.revision}")
        self.index = ReviewIndex(self.args.data, embedder, reranker)
        return self.index

    def __exit__(self, *exc):
        self.index.close()
        return False


if __name__ == "__main__":
    sys.exit(main())
