"""Vector, BM25, and Reciprocal Rank Fusion (RRF) hybrid retriever."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import chromadb
from chromadb.errors import ChromaError
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings
from rank_bm25 import BM25Okapi

from langgraph_rag.config import ConfigError, Settings
from langgraph_rag.ingest import (
    BM25_CORPUS_FILENAME,
    ChunkRecord,
    load_bm25_corpus,
)
from langgraph_rag.providers import build_embeddings, tokenize_text

RetrievalMode = Literal["vector", "bm25", "hybrid"]


class IndexNotFoundError(FileNotFoundError):
    """Raised when retrieval runs before ingestion or with an incompatible index."""


@dataclass(frozen=True)
class RetrievedChunk:
    """Single retrieved chunk with score and component ranks."""

    chunk_id: str
    content: str
    metadata: dict[str, Any]
    score: float
    vector_rank: int | None = None
    bm25_rank: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "content": self.content,
            "metadata": dict(self.metadata),
            "score": self.score,
            "vector_rank": self.vector_rank,
            "bm25_rank": self.bm25_rank,
        }


def tokenize(text: str) -> list[str]:
    return tokenize_text(text)


def reciprocal_rank_fusion(
    ranked_lists: dict[str, list[RetrievedChunk]],
    rrf_k: int = 60,
    top_k: int = 4,
) -> list[RetrievedChunk]:
    """Combine dense and lexical ranked lists via Reciprocal Rank Fusion."""
    if rrf_k <= 0:
        raise ValueError("rrf_k must be > 0")
    if top_k <= 0:
        return []

    scores: dict[str, float] = {}
    chunks_by_id: dict[str, RetrievedChunk] = {}
    ranks_by_id: dict[str, dict[str, int]] = {}

    for list_name, items in ranked_lists.items():
        for rank, item in enumerate(items, start=1):
            cid = item.chunk_id
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)
            chunks_by_id.setdefault(cid, item)
            ranks_by_id.setdefault(cid, {})[list_name] = rank

    ordered_ids = sorted(scores.keys(), key=lambda cid: (-scores[cid], cid))[:top_k]
    return [
        RetrievedChunk(
            chunk_id=cid,
            content=chunks_by_id[cid].content,
            metadata=chunks_by_id[cid].metadata,
            score=scores[cid],
            vector_rank=ranks_by_id[cid].get("vector"),
            bm25_rank=ranks_by_id[cid].get("bm25"),
        )
        for cid in ordered_ids
    ]


class HybridRetriever:
    """Unified Chroma dense + Lucene BM25 + RRF hybrid retriever."""

    def __init__(
        self,
        settings: Settings,
        embeddings: Embeddings | None = None,
    ) -> None:
        self.settings = settings
        bm25_path = settings.index_dir / BM25_CORPUS_FILENAME
        if not bm25_path.is_file():
            raise IndexNotFoundError(
                f"Index not found at '{settings.index_dir}'. "
                "Run `python -m langgraph_rag ingest` first."
            )

        corpus = load_bm25_corpus(bm25_path)
        self.records: list[ChunkRecord] = corpus.records
        if not self.records:
            raise IndexNotFoundError(
                f"Index at '{settings.index_dir}' contains 0 chunks. "
                "Run `python -m langgraph_rag ingest` first."
            )

        client = chromadb.PersistentClient(path=str(settings.index_dir))
        existing = {c.name for c in client.list_collections()}
        if corpus.collection not in existing:
            raise IndexNotFoundError(
                f"Chroma collection '{corpus.collection}' missing in '{settings.index_dir}'. "
                "Run `python -m langgraph_rag ingest` first."
            )
        chroma_count = client.get_collection(corpus.collection).count()
        if chroma_count != len(self.records):
            raise IndexNotFoundError(
                f"Chroma index ({chroma_count} chunks) is out of sync with BM25 corpus "
                f"({len(self.records)} chunks). Run `python -m langgraph_rag ingest` to rebuild."
            )

        emb = embeddings if embeddings is not None else build_embeddings(settings)
        self.vectorstore = Chroma(
            client=client,
            collection_name=corpus.collection,
            embedding_function=emb,
        )

        tokenized_corpus = [tokenize(rec.content) for rec in self.records]
        if any(tokenized_corpus):
            self._bm25: BM25Okapi | None = BM25Okapi(tokenized_corpus)
            n_docs = len(self.records)
            term_doc_counts: dict[str, int] = {}
            for freqs in self._bm25.doc_freqs:
                for term in freqs:
                    term_doc_counts[term] = term_doc_counts.get(term, 0) + 1
            self._bm25.idf = {
                term: math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                for term, df in term_doc_counts.items()
            }
        else:
            self._bm25 = None

    @staticmethod
    def _matches_filter(
        metadata: dict[str, Any],
        category: str | None,
        source: str | None,
    ) -> bool:
        if category is not None and metadata.get("category") != category:
            return False
        if source is not None and metadata.get("source") != source:
            return False
        return True

    @staticmethod
    def _build_chroma_filter(
        category: str | None,
        source: str | None,
    ) -> dict[str, Any] | None:
        clauses: list[dict[str, Any]] = []
        if category is not None:
            clauses.append({"category": category})
        if source is not None:
            clauses.append({"source": source})
        if not clauses:
            return None
        if len(clauses) == 1:
            return clauses[0]
        return {"$and": clauses}

    def _retrieve_vector(
        self,
        query: str,
        k: int,
        matching_count: int,
        category: str | None,
        source: str | None,
        min_vector_score: float | None,
    ) -> list[RetrievedChunk]:
        if matching_count <= 0 or k <= 0:
            return []
        fetch_k = min(k, matching_count)
        where = self._build_chroma_filter(category, source)
        try:
            raw_hits = self.vectorstore.similarity_search_with_score(
                query,
                k=fetch_k,
                filter=where,
            )
        except ChromaError as exc:
            if "dimension" in str(exc).lower():
                raise IndexNotFoundError(
                    "Embedding dimension mismatch with existing Chroma index. "
                    "Re-run `python -m langgraph_rag ingest` after changing RAG_PROVIDER or RAG_EMBED_MODEL."
                ) from exc
            raise

        results: list[RetrievedChunk] = []
        rank = 0
        for doc, distance in raw_hits:
            score_val = 1.0 - float(distance)
            if min_vector_score is not None and score_val < min_vector_score:
                continue
            rank += 1
            cid = str(doc.metadata.get("chunk_id", f"unknown#{rank}"))
            results.append(
                RetrievedChunk(
                    chunk_id=cid,
                    content=doc.page_content,
                    metadata=dict(doc.metadata),
                    score=score_val,
                    vector_rank=rank,
                )
            )
        return results

    def _retrieve_bm25(
        self,
        query: str,
        k: int,
        category: str | None,
        source: str | None,
    ) -> list[RetrievedChunk]:
        if k <= 0 or self._bm25 is None:
            return []
        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        raw_scores = self._bm25.get_scores(query_tokens)
        scored: list[tuple[float, ChunkRecord]] = []
        for rec, score in zip(self.records, raw_scores):
            val = float(score)
            if val <= 0.0:
                continue
            if not self._matches_filter(rec.metadata, category, source):
                continue
            scored.append((val, rec))

        scored.sort(key=lambda pair: (-pair[0], pair[1].chunk_id))
        return [
            RetrievedChunk(
                chunk_id=rec.chunk_id,
                content=rec.content,
                metadata=dict(rec.metadata),
                score=val,
                bm25_rank=rank,
            )
            for rank, (val, rec) in enumerate(scored[:k], start=1)
        ]

    def retrieve(
        self,
        query: str,
        mode: RetrievalMode = "hybrid",
        k: int = 4,
        category: str | None = None,
        source: str | None = None,
        min_vector_score: float | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve top-k chunks via vector, bm25, or hybrid RRF."""
        if mode not in ("vector", "bm25", "hybrid"):
            raise ValueError(
                f"Invalid retrieval mode={mode!r}. Expected 'vector', 'bm25', or 'hybrid'."
            )
        if not query or not query.strip() or k <= 0:
            return []

        effective_threshold = (
            min_vector_score
            if min_vector_score is not None
            else self.settings.min_vector_score
        )
        if effective_threshold is not None and not math.isfinite(effective_threshold):
            raise ConfigError(
                f"Invalid min_vector_score={effective_threshold!r}. Must be finite."
            )

        matching_count = sum(
            1
            for rec in self.records
            if self._matches_filter(rec.metadata, category, source)
        )
        if matching_count == 0:
            return []

        if mode == "vector":
            return self._retrieve_vector(
                query, k, matching_count, category, source, effective_threshold
            )
        if mode == "bm25":
            return self._retrieve_bm25(query, k, category, source)

        candidate_k = min(max(k * 3, 10), matching_count)
        vector_hits = self._retrieve_vector(
            query, candidate_k, matching_count, category, source, effective_threshold
        )
        bm25_hits = self._retrieve_bm25(query, candidate_k, category, source)
        if not vector_hits and not bm25_hits:
            return []
        return reciprocal_rank_fusion(
            {"vector": vector_hits, "bm25": bm25_hits},
            rrf_k=60,
            top_k=k,
        )
