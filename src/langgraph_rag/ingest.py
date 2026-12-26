"""Path-safe document loading, structure-aware chunking, and Chroma + JSON ingest."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

from langgraph_rag.config import Settings
from langgraph_rag.providers import build_embeddings

COLLECTION_NAME = "langgraph_rag_chunks"
BM25_CORPUS_FILENAME = "bm25_corpus.json"
ALLOWED_EXTENSIONS = frozenset({".md", ".txt"})

_MARKDOWN_HEADERS = [
    ("#", "h1"),
    ("##", "h2"),
    ("###", "h3"),
]


class UnsafePathError(ValueError):
    """Raised when a document path escapes the allowed base directory."""


@dataclass(frozen=True)
class ChunkRecord:
    """UTF-8 JSON serialized chunk record for BM25 indexing."""

    chunk_id: str
    content: str
    metadata: dict[str, Any]


@dataclass(frozen=True)
class IngestStats:
    """Summary returned after indexing the corpus."""

    documents_loaded: int
    chunks_indexed: int
    index_dir: Path
    bm25_corpus_path: Path


def resolve_safe_path(path: Path, base_dir: Path) -> Path:
    """Resolve `path` and guarantee it remains inside `base_dir`."""
    base_resolved = base_dir.resolve()
    target_resolved = path.resolve()
    if not target_resolved.is_relative_to(base_resolved):
        raise UnsafePathError(
            f"Path {path} resolves outside allowed directory {base_dir}."
        )
    return target_resolved


def _infer_category(stem: str) -> str:
    lower = stem.lower()
    if "error" in lower or "runbook" in lower:
        return "errors"
    if "ops" in lower or "cluster" in lower:
        return "ops"
    if "security" in lower or "compliance" in lower:
        return "security"
    if "pricing" in lower or "sla" in lower:
        return "pricing"
    return "general"


def load_documents(docs_dir: Path) -> list[Document]:
    """Load `.md`/`.txt` documents under `docs_dir` with external & internal symlink guards."""
    if not docs_dir.exists() or not docs_dir.is_dir():
        raise FileNotFoundError(f"Documents directory not found: {docs_dir}")

    base_resolved = docs_dir.resolve()
    docs: list[Document] = []
    seen_resolved: set[Path] = set()

    for entry in sorted(docs_dir.rglob("*")):
        rel_parts = entry.relative_to(docs_dir).parts
        if any(part.startswith(".") for part in rel_parts):
            continue
        if entry.is_dir() and not entry.is_symlink():
            continue
        if entry.suffix.lower() not in ALLOWED_EXTENSIONS:
            continue

        resolved = resolve_safe_path(entry, base_resolved)
        if not resolved.is_file() or resolved in seen_resolved:
            continue
        resolved_rel = resolved.relative_to(base_resolved)
        if any(part.startswith(".") for part in resolved_rel.parts):
            continue
        if resolved.suffix.lower() not in ALLOWED_EXTENSIONS:
            continue
        seen_resolved.add(resolved)

        text = resolved.read_text(encoding="utf-8").strip()
        if not text:
            continue

        docs.append(
            Document(
                page_content=text,
                metadata={
                    "source": resolved_rel.as_posix(),
                    "stem": resolved.stem,
                    "category": _infer_category(resolved.stem),
                    "ext": resolved.suffix.lower(),
                },
            )
        )
    return docs


def split_documents_structured(
    docs: list[Document],
    chunk_size: int = 500,
    chunk_overlap: int = 80,
) -> list[Document]:
    """Two-stage MarkdownHeader + RecursiveCharacter splitting with collision-free IDs."""
    md_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=_MARKDOWN_HEADERS,
        strip_headers=False,
    )
    char_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    norm_stem_counts: dict[str, int] = {}
    for doc in docs:
        src = str(doc.metadata.get("source", "unknown"))
        norm_stem = "_".join(Path(src).with_suffix("").as_posix().split())
        norm_stem_counts[norm_stem] = norm_stem_counts.get(norm_stem, 0) + 1

    output: list[Document] = []
    for doc in docs:
        source = str(doc.metadata.get("source", "unknown"))
        stem = str(doc.metadata.get("stem") or Path(source).stem)
        category = str(doc.metadata.get("category", "general"))
        ext = str(doc.metadata.get("ext") or Path(source).suffix.lower())
        norm_stem = "_".join(Path(source).with_suffix("").as_posix().split())
        if norm_stem_counts.get(norm_stem, 0) > 1:
            short_hash = hashlib.sha256(source.encode("utf-8")).hexdigest()[:6]
            chunk_prefix = f"{norm_stem}_{short_hash}"
        else:
            chunk_prefix = norm_stem

        if ext == ".md":
            section_docs = md_splitter.split_text(doc.page_content)
        else:
            section_docs = [Document(page_content=doc.page_content, metadata={})]
        if not section_docs:
            section_docs = [Document(page_content=doc.page_content, metadata={})]

        sub_chunks = char_splitter.split_documents(section_docs)
        for idx, chunk in enumerate(sub_chunks):
            headers = [
                str(chunk.metadata[k]).strip()
                for k in ("h1", "h2", "h3")
                if chunk.metadata.get(k)
            ]
            section_path = " > ".join(headers) if headers else stem
            chunk_id = f"{chunk_prefix}#{idx}"
            meta: dict[str, Any] = {
                "chunk_id": chunk_id,
                "chunk_index": idx,
                "source": source,
                "category": category,
                "section_path": section_path,
            }
            for k in ("h1", "h2", "h3"):
                if chunk.metadata.get(k):
                    meta[k] = str(chunk.metadata[k]).strip()
            output.append(
                Document(page_content=chunk.page_content.strip(), metadata=meta)
            )
    return output


def save_bm25_corpus(chunks: list[Document], path: Path) -> None:
    """Persist chunk corpus safely as UTF-8 JSON via atomic rename (never pickle)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [
        {
            "chunk_id": str(chunk.metadata["chunk_id"]),
            "content": chunk.page_content,
            "metadata": dict(chunk.metadata),
        }
        for chunk in chunks
    ]
    tmp_path = path.with_suffix(".json.tmp")
    tmp_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    tmp_path.replace(path)


def load_bm25_corpus(path: Path) -> list[ChunkRecord]:
    """Load persisted UTF-8 JSON chunk records."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"Corrupted BM25 corpus file (expected JSON list): {path}")
    records: list[ChunkRecord] = []
    for item in raw:
        if not isinstance(item, dict) or "chunk_id" not in item or "content" not in item:
            raise ValueError(f"Corrupted chunk entry in BM25 corpus file: {path}")
        records.append(
            ChunkRecord(
                chunk_id=str(item["chunk_id"]),
                content=str(item["content"]),
                metadata=dict(item.get("metadata") or {}),
            )
        )
    return records


def ingest_corpus(
    settings: Settings,
    embeddings: Embeddings | None = None,
) -> IngestStats:
    """Load, chunk, and idempotently index documents into Chroma (cosine) + BM25 JSON."""
    docs = load_documents(settings.docs_dir)
    if not docs:
        raise ValueError(f"No .md or .txt documents found in {settings.docs_dir}")

    chunks = split_documents_structured(
        docs,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    if not chunks:
        raise ValueError(f"Chunking produced 0 chunks from {settings.docs_dir}")

    chunk_ids = [str(c.metadata["chunk_id"]) for c in chunks]
    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError(
            "Duplicate chunk_id detected; aborting ingest before modifying index."
        )

    emb = embeddings if embeddings is not None else build_embeddings(settings)
    # Pre-compute embeddings BEFORE deleting existing Chroma collection so a provider
    # outage (e.g. Ollama stopped or invalid API key) never wipes a working index.
    texts = [c.page_content for c in chunks]
    vectors = emb.embed_documents(texts)

    settings.index_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(settings.index_dir))
    existing = {c.name for c in client.list_collections()}
    if COLLECTION_NAME in existing:
        client.delete_collection(name=COLLECTION_NAME)

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    collection.add(
        ids=chunk_ids,
        embeddings=vectors,
        documents=texts,
        metadatas=[dict(c.metadata) for c in chunks],
    )

    bm25_path = settings.index_dir / BM25_CORPUS_FILENAME
    save_bm25_corpus(chunks, bm25_path)

    return IngestStats(
        documents_loaded=len(docs),
        chunks_indexed=len(chunks),
        index_dir=settings.index_dir,
        bm25_corpus_path=bm25_path,
    )
