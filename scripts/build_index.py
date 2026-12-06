"""CLI script to parse FIDE Laws of Chess and build ChromaDB + BM25 corpus."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.download_data import download_fide_laws
from src.ingestion.indexer import build_index


def main() -> None:
    download_fide_laws(force=False)
    chunks = build_index(rebuild=True)
    print(f"[build_index] Done! Total FIDE chunks indexed: {len(chunks)}")
    sample = chunks[:5]
    for c in sample:
        print(f"  - {c.chunk_id} | {c.article_id} ({len(c.raw_text)} chars)")


if __name__ == "__main__":
    main()
