"""Hybrid retrieval combining ChromaDB dense search and BM25 sparse search via RRF."""

from __future__ import annotations

import json
import re
from pathlib import Path

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from src.config import Settings, get_settings
from src.models import RetrievedChunk, RuleChunk

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)*")


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize text while keeping dotted FIDE article numbers (e.g., 3.8.2) intact."""
    return TOKEN_PATTERN.findall(text.lower())


class HybridRetriever:
    """Retrieves candidate FIDE rule chunks using Dense Vector + BM25 + RRF."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._embedder: SentenceTransformer | None = None
        self._collection = None
        self._chunks: list[RuleChunk] = []
        self._chunk_by_id: dict[str, RuleChunk] = {}
        self._bm25: BM25Okapi | None = None

    def _ensure_loaded(self) -> None:
        if self._embedder is None:
            self._embedder = SentenceTransformer(
                self.settings.embedding_model_name,
                device=self.settings.device,
            )

        if self._collection is None:
            vs_dir = Path(self.settings.vectorstore_dir)
            if not vs_dir.exists():
                raise FileNotFoundError(
                    f"Vectorstore chưa tồn tại tại {vs_dir}. Hãy chạy: python scripts/build_index.py"
                )
            client = chromadb.PersistentClient(path=str(vs_dir))
            self._collection = client.get_collection(self.settings.chroma_collection_name)

        if self._bm25 is None:
            chunks_file = self.settings.chunks_file
            if not chunks_file.exists():
                raise FileNotFoundError(
                    f"Chunks file chưa tồn tại tại {chunks_file}. Hãy chạy: python scripts/build_index.py"
                )
            raw_items = json.loads(chunks_file.read_text(encoding="utf-8"))
            self._chunks = [RuleChunk.from_dict(item) for item in raw_items]
            self._chunk_by_id = {c.chunk_id: c for c in self._chunks}
            corpus_tokens = [tokenize_for_bm25(c.text) for c in self._chunks]
            self._bm25 = BM25Okapi(corpus_tokens)

    def retrieve(
        self,
        query: str,
        use_bm25: bool = True,
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve ranked candidate chunks with full dense/BM25/RRF scores."""
        self._ensure_loaded()
        assert self._embedder is not None
        assert self._collection is not None
        assert self._bm25 is not None

        limit = top_k or self.settings.rerank_candidates
        dense_k = min(self.settings.dense_top_k, len(self._chunks))

        # 1. Dense semantic search (BGE query prefix for asymmetric retrieval)
        query_embedding = self._embedder.encode(
            BGE_QUERY_PREFIX + query,
            normalize_embeddings=True,
        ).tolist()

        dense_res = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=dense_k,
            include=["distances"],
        )
        dense_ids: list[str] = dense_res["ids"][0] if dense_res["ids"] else []
        dense_distances: list[float] = dense_res["distances"][0] if dense_res["distances"] else []

        # Chroma cosine distance = 1 - cosine_similarity
        dense_scores: dict[str, float] = {}
        dense_ranks: dict[str, int] = {}
        for rank, (cid, dist) in enumerate(zip(dense_ids, dense_distances), start=1):
            dense_scores[cid] = max(0.0, 1.0 - float(dist))
            dense_ranks[cid] = rank

        if not use_bm25:
            results = [
                RetrievedChunk(
                    chunk=self._chunk_by_id[cid],
                    dense_score=dense_scores[cid],
                    bm25_score=0.0,
                    rrf_score=dense_scores[cid],
                )
                for cid in dense_ids
                if cid in self._chunk_by_id
            ]
            return results[:limit]

        # 2. Sparse lexical search (BM25)
        query_tokens = tokenize_for_bm25(query)
        bm25_scores_arr = self._bm25.get_scores(query_tokens) if query_tokens else []
        bm25_ranked_indices = sorted(
            range(len(bm25_scores_arr)),
            key=lambda idx: bm25_scores_arr[idx],
            reverse=True,
        )[: self.settings.bm25_top_k]

        bm25_scores: dict[str, float] = {}
        bm25_ranks: dict[str, int] = {}
        for rank, idx in enumerate(bm25_ranked_indices, start=1):
            score = float(bm25_scores_arr[idx])
            if score <= 0.0:
                continue
            cid = self._chunks[idx].chunk_id
            bm25_scores[cid] = score
            bm25_ranks[cid] = rank

        # 3. Weighted Reciprocal Rank Fusion (favor semantic rank slightly while keeping BM25 exact recall)
        rrf_k = self.settings.rrf_k
        candidate_ids = set(dense_ranks.keys()) | set(bm25_ranks.keys())
        fused: list[RetrievedChunk] = []
        for cid in candidate_ids:
            if cid not in self._chunk_by_id:
                continue
            rrf = 0.0
            if cid in dense_ranks:
                rrf += 0.65 / (rrf_k + dense_ranks[cid])
            if cid in bm25_ranks:
                rrf += 0.35 / (rrf_k + bm25_ranks[cid])
            fused.append(
                RetrievedChunk(
                    chunk=self._chunk_by_id[cid],
                    dense_score=dense_scores.get(cid, 0.0),
                    bm25_score=bm25_scores.get(cid, 0.0),
                    rrf_score=rrf,
                )
            )

        fused.sort(key=lambda item: item.rrf_score, reverse=True)
        return fused[:limit]
