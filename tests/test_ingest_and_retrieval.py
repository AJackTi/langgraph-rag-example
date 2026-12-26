from pathlib import Path

import chromadb
import pytest

from langgraph_rag.config import ConfigError, Settings
from langgraph_rag.ingest import (
    BM25_CORPUS_FILENAME,
    COLLECTION_NAME,
    UnsafePathError,
    ingest_corpus,
    load_bm25_corpus,
    load_documents,
    resolve_safe_path,
)
from langgraph_rag.providers import FakeHashEmbeddings
from langgraph_rag.retrieval import (
    HybridRetriever,
    IndexNotFoundError,
    RetrievedChunk,
    reciprocal_rank_fusion,
)


def _settings(tmp_path: Path, docs_dir: Path | None = None) -> Settings:
    return Settings(
        provider="fake",
        chat_model="fake-agentic",
        embed_model="fake-hash-128",
        ollama_base_url="http://127.0.0.1:11434",
        openai_api_key=None,
        openai_base_url=None,
        docs_dir=docs_dir if docs_dir is not None else tmp_path / "docs",
        index_dir=tmp_path / ".chroma",
    )


def test_path_safety_blocks_traversal_external_and_internal_symlinks(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    outside = tmp_path / "outside.md"
    outside.write_text("SECRET", encoding="utf-8")

    with pytest.raises(UnsafePathError):
        resolve_safe_path(docs / ".." / "outside.md", docs)

    (docs / "ok.md").write_text("# OK\nValid content.\n", encoding="utf-8")
    hidden = docs / ".hidden.md"
    hidden.write_text("HIDDEN", encoding="utf-8")
    binary = docs / "data.bin"
    binary.write_text("BINARY", encoding="utf-8")
    (docs / "sym_hidden.md").symlink_to(hidden)
    (docs / "sym_bin.md").symlink_to(binary)

    loaded = load_documents(docs)
    assert [d.metadata["source"] for d in loaded] == ["ok.md"]

    (docs / "escape.md").symlink_to(outside)
    with pytest.raises(UnsafePathError):
        load_documents(docs)


def test_ingest_collision_free_ids_and_both_stores_reset_on_delete(tmp_path):
    docs = tmp_path / "docs"
    (docs / "team_a").mkdir(parents=True)
    (docs / "team_b").mkdir(parents=True)
    doc_a = docs / "team_a" / "guide.md"
    doc_b = docs / "team_b" / "guide.md"
    doc_t = docs / "team_a" / "guide.txt"
    doc_a.write_text("# Team A\nNDB-1042 PgBouncer.\n", encoding="utf-8")
    doc_b.write_text("# Team B\nNDB-2099 TLS cert.\n", encoding="utf-8")
    doc_t.write_text("Plain text NDB-3015.", encoding="utf-8")

    settings = _settings(tmp_path, docs)
    emb = FakeHashEmbeddings()
    s1 = ingest_corpus(settings, embeddings=emb)
    s2 = ingest_corpus(settings, embeddings=emb)
    assert s1.chunks_indexed == s2.chunks_indexed

    client = chromadb.PersistentClient(path=str(settings.index_dir))
    assert client.get_collection(COLLECTION_NAME).count() == s2.chunks_indexed
    records = load_bm25_corpus(settings.index_dir / BM25_CORPUS_FILENAME)
    assert len({r.chunk_id for r in records}) == len(records)

    doc_b.unlink()
    s3 = ingest_corpus(settings, embeddings=emb)
    assert s3.documents_loaded == 2
    after_records = load_bm25_corpus(settings.index_dir / BM25_CORPUS_FILENAME)
    assert all(r.metadata["source"] != "team_b/guide.md" for r in after_records)
    col = client.get_collection(COLLECTION_NAME)
    assert col.count() == s3.chunks_indexed
    metas = col.get(include=["metadatas"])["metadatas"]
    assert all(m["source"] != "team_b/guide.md" for m in metas)


def test_rrf_and_retriever_edge_cases(tmp_path):
    a = RetrievedChunk("a#0", "A", {}, 0.9)
    b = RetrievedChunk("b#0", "B", {}, 0.8)
    c = RetrievedChunk("c#0", "C", {}, 0.7)
    fused = reciprocal_rank_fusion({"vector": [a, b], "bm25": [b, c]}, rrf_k=60, top_k=2)
    assert fused[0].chunk_id == "b#0"

    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "error_codes.md").write_text(
        "# Errors\n\n### NDB-1042\nPgBouncer max_client_conn.\n", encoding="utf-8"
    )
    settings = _settings(tmp_path, docs)

    # Missing index -> IndexNotFoundError
    with pytest.raises(IndexNotFoundError, match="ingest"):
        HybridRetriever(settings, embeddings=FakeHashEmbeddings())

    ingest_corpus(settings, embeddings=FakeHashEmbeddings(dim=64))

    # Dimension mismatch -> IndexNotFoundError
    mismatch_ret = HybridRetriever(settings, embeddings=FakeHashEmbeddings(dim=128))
    with pytest.raises(IndexNotFoundError, match="ingest"):
        mismatch_ret.retrieve("NDB-1042", mode="vector", k=3)

    # Valid retrieval + NaN threshold rejected + pre-RRF min_vector_score
    ret = HybridRetriever(settings, embeddings=FakeHashEmbeddings(dim=64))
    hits = ret.retrieve("NDB-1042", mode="hybrid", k=3)
    assert hits and "NDB-1042" in hits[0].content
    with pytest.raises(ConfigError, match="min_vector_score"):
        ret.retrieve("NDB-1042", mode="hybrid", k=3, min_vector_score=float("nan"))
    assert ret.retrieve("mars submarine", mode="vector", k=3, min_vector_score=0.99) == []

    # Punctuation-only corpus never triggers BM25 ZeroDivisionError
    punct_docs = tmp_path / "punct_docs"
    punct_docs.mkdir()
    (punct_docs / "sym.txt").write_text("--- !!! ???", encoding="utf-8")
    p_settings = Settings(
        provider="fake",
        chat_model="fake-agentic",
        embed_model="fake-hash-128",
        ollama_base_url="http://127.0.0.1:11434",
        openai_api_key=None,
        openai_base_url=None,
        docs_dir=punct_docs,
        index_dir=tmp_path / ".chroma_punct",
    )
    ingest_corpus(p_settings, embeddings=FakeHashEmbeddings())
    p_ret = HybridRetriever(p_settings, embeddings=FakeHashEmbeddings())
    assert p_ret.retrieve("anything", mode="bm25", k=3) == []


def test_ingest_preserves_existing_index_when_embeddings_fail_and_retriever_catches_desync(
    tmp_path,
):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "error_codes.md").write_text(
        "# Errors\n\n### NDB-1042\nPgBouncer pool.\n", encoding="utf-8"
    )
    settings = _settings(tmp_path, docs)
    good_emb = FakeHashEmbeddings()
    stats = ingest_corpus(settings, embeddings=good_emb)
    assert stats.chunks_indexed > 0

    class BrokenEmbeddings(FakeHashEmbeddings):
        def embed_documents(self, texts):
            raise RuntimeError("Ollama daemon offline")

    with pytest.raises(RuntimeError, match="Ollama daemon offline"):
        ingest_corpus(settings, embeddings=BrokenEmbeddings())

    # Existing Chroma collection must remain intact!
    client = chromadb.PersistentClient(path=str(settings.index_dir))
    assert client.get_collection(COLLECTION_NAME).count() == stats.chunks_indexed

    # If Chroma is emptied externally while bm25_corpus.json remains, HybridRetriever must fail fast
    client.delete_collection(name=COLLECTION_NAME)
    client.create_collection(name=COLLECTION_NAME)
    with pytest.raises(IndexNotFoundError, match="ingest"):
        HybridRetriever(settings, embeddings=good_emb)


def test_ingest_deduplicates_internal_symlink_and_disambiguates_space_vs_underscore_names(
    tmp_path,
):
    docs = tmp_path / "docs"
    docs.mkdir()
    ok = docs / "ok.md"
    ok.write_text("# OK\nBase content.\n", encoding="utf-8")
    (docs / "alias.md").symlink_to(ok)
    (docs / "my guide.md").write_text("# Space\nGuide A.\n", encoding="utf-8")
    (docs / "my_guide.md").write_text("# Underscore\nGuide B.\n", encoding="utf-8")

    settings = _settings(tmp_path, docs)
    stats = ingest_corpus(settings, embeddings=FakeHashEmbeddings())
    assert stats.documents_loaded == 3
    records = load_bm25_corpus(settings.index_dir / BM25_CORPUS_FILENAME)
    assert len({r.chunk_id for r in records}) == len(records) == stats.chunks_indexed
