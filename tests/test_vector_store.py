"""Tests for FAISS VectorStore, filtering, multi-doc balanced search, and persistence."""

from __future__ import annotations

from pathlib import Path

from src.embeddings import LocalHashingEmbeddingProvider
from src.models import DocumentChunk, DocumentInfo, DocumentStatus
from src.vector_store import VectorStore


def _make_doc_and_chunks(doc_id: str, name: str, texts: list[tuple[int, str]]):
    chunks = [
        DocumentChunk(
            chunk_id=f"{doc_id}_p{page}_c{idx}",
            doc_id=doc_id,
            doc_name=name,
            page_number=page,
            chunk_index=idx,
            text=txt,
            char_count=len(txt),
        )
        for idx, (page, txt) in enumerate(texts)
    ]
    info = DocumentInfo(
        doc_id=doc_id,
        file_name=name,
        file_size_bytes=1024,
        page_count=max(p for p, _ in texts),
        chunk_count=len(chunks),
        status=DocumentStatus.READY,
    )
    return info, chunks


def test_add_filter_remove_and_persist(tmp_path: Path) -> None:
    embedder = LocalHashingEmbeddingProvider(n_features=256)
    store = VectorStore(dimension=embedder.dimension)

    info_a, chunks_a = _make_doc_and_chunks(
        "docA",
        "alpha.pdf",
        [(1, "Python and FAISS enable fast vector similarity search for documents.")],
    )
    info_b, chunks_b = _make_doc_and_chunks(
        "docB",
        "beta.pdf",
        [(3, "Financial compliance audits require quarterly risk assessments.")],
    )

    store.add_document(info_a, chunks_a, embedder.embed_documents([c.text for c in chunks_a]))
    store.add_document(info_b, chunks_b, embedder.embed_documents([c.text for c in chunks_b]))

    # Deduplication check: adding docA again should not duplicate chunks
    store.add_document(info_a, chunks_a, embedder.embed_documents([c.text for c in chunks_a]))
    assert store.total_chunks == 2

    # Filtered search
    q_vec = embedder.embed_query("FAISS vector similarity search")
    hits_b_only = store.search(q_vec, top_k=5, doc_ids_filter=["docB"], min_score=0.0)
    assert all(h.chunk.doc_id == "docB" for h in hits_b_only)

    # Balanced multi-doc search
    balanced = store.search_balanced(q_vec, top_k=4, min_score=0.0)
    doc_ids_returned = {h.chunk.doc_id for h in balanced}
    assert doc_ids_returned == {"docA", "docB"}

    # Persistence round-trip
    store.save(tmp_path)
    loaded = VectorStore.load(tmp_path)
    assert loaded is not None
    assert loaded.total_chunks == 2
    assert set(loaded.documents.keys()) == {"docA", "docB"}

    # Remove document
    assert loaded.remove_document("docA") is True
    assert loaded.total_chunks == 1
    assert "docA" not in loaded.documents
