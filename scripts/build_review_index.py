"""Build the Phase 2 review search index: data/reviews.db (text, metadata, FTS5) and data/review_embeddings.npy.

Usage:
    python scripts/build_review_index.py
    python scripts/build_review_index.py --csv-dir data/raw/archive --db data/olist.db --out data
    python scripts/build_review_index.py --revision <commit>   # pin the embedding model snapshot

Needs the "retrieval" extra (CPU PyTorch + sentence-transformers). The first run downloads
intfloat/multilingual-e5-small from Hugging Face; the snapshot's commit hash is recorded in the index.
No paid API calls. data/olist.db is opened read-only and is not changed.
"""

import argparse
import sys
from pathlib import Path

try:
    import agent  # noqa: F401
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent.config import ROOT
from agent.review_index import EMBED_MODEL, SentenceTransformerEmbedder, build_index


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--csv-dir", type=Path, default=ROOT / "data" / "raw" / "archive")
    parser.add_argument("--db", type=Path, default=ROOT / "data" / "olist.db")
    parser.add_argument("--out", type=Path, default=ROOT / "data")
    parser.add_argument("--model", default=EMBED_MODEL)
    parser.add_argument("--revision", default=None, help="Hugging Face commit to pin (default: latest)")
    args = parser.parse_args(argv)

    embedder = SentenceTransformerEmbedder(args.model, args.revision)
    print(f"model: {embedder.name} @ {embedder.revision}")
    facts = build_index(args.csv_dir, args.db, args.out, embedder)
    width = max(map(len, facts))
    for key, value in facts.items():
        print(f"{key:<{width}}  {value}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
