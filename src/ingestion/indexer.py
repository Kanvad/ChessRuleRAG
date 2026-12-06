"""Build persistent ChromaDB vector index and processed JSON chunks for BM25."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

from src.config import Settings, get_settings
from src.ingestion.chunker import build_rule_chunks
from src.ingestion.parser import load_source_blocks
from src.models import RuleChunk


def build_index(settings: Settings | None = None, rebuild: bool = True) -> list[RuleChunk]:
    """Parse FIDE source document, chunk by Article, and index into ChromaDB."""
    cfg = settings or get_settings()
    cfg.processed_data_dir.mkdir(parents=True, exist_ok=True)

    source_name, blocks = load_source_blocks(cfg.raw_data_dir)
    chunks = build_rule_chunks(source_name, blocks)
    if not chunks:
        raise RuntimeError("Không tạo được chunk nào từ tài liệu FIDE.")

    # Save processed chunks JSON (used by BM25 retriever and diagnostics)
    cfg.chunks_file.write_text(
        json.dumps([c.to_dict() for c in chunks], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[indexer] Saved {len(chunks)} structured chunks -> {cfg.chunks_file}")

    # Rebuild ChromaDB persistent store cleanly
    vs_dir = Path(cfg.vectorstore_dir)
    if rebuild and vs_dir.exists():
        shutil.rmtree(vs_dir)
    vs_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[indexer] Loading embedding model '{cfg.embedding_model_name}' on {cfg.device} ..."
    )
    embedder = SentenceTransformer(cfg.embedding_model_name, device=cfg.device)
    texts = [c.text for c in chunks]
    embeddings = embedder.encode(
        texts,
        batch_size=32,
        show_progress_bar=False,
        normalize_embeddings=True,
    ).tolist()

    client = chromadb.PersistentClient(path=str(vs_dir))
    collection = client.get_or_create_collection(
        name=cfg.chroma_collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    collection.upsert(
        ids=[c.chunk_id for c in chunks],
        documents=texts,
        embeddings=embeddings,
        metadatas=[
            {
                "article_id": c.article_id,
                "parent_article": c.parent_article,
                "section_title": c.section_title,
                "source_doc": c.source_doc,
                "page_number": c.page_number,
            }
            for c in chunks
        ],
    )
    print(
        f"[indexer] Indexed {collection.count()} chunks into ChromaDB collection "
        f"'{cfg.chroma_collection_name}' at {vs_dir}"
    )
    return chunks
