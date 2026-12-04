"""Vector store backed by FAISS (with automatic NumPy cosine-similarity fallback)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np

try:
    import faiss  # type: ignore[import-untyped]

    _FAISS_AVAILABLE = True
except Exception:
    faiss = None  # type: ignore[assignment]
    _FAISS_AVAILABLE = False

from src.models import DocumentChunk, DocumentInfo, DocumentStatus, PageText, RetrievedChunk


class VectorStore:
    """
    Vector store supporting document deduplication, filtering, balanced multi-doc search,
    and disk persistence. Uses FAISS IndexFlatIP when available, with an exact NumPy
    inner-product fallback if FAISS native DLLs cannot be loaded.
    """

    def __init__(self, dimension: int) -> None:
        self.dimension = dimension
        self._use_faiss = _FAISS_AVAILABLE
        self._index = faiss.IndexFlatIP(dimension) if self._use_faiss else None
        self._chunks: list[DocumentChunk] = []
        self._vectors: np.ndarray = np.zeros((0, dimension), dtype=np.float32)
        self._documents: dict[str, DocumentInfo] = {}

    @property
    def backend_name(self) -> str:
        return "FAISS" if self._use_faiss else "NumPy-IP"

    @property
    def documents(self) -> dict[str, DocumentInfo]:
        return self._documents

    @property
    def total_chunks(self) -> int:
        return len(self._chunks)

    def has_document(self, doc_id: str) -> bool:
        return doc_id in self._documents

    def get_document_chunks(self, doc_id: str) -> list[DocumentChunk]:
        return [c for c in self._chunks if c.doc_id == doc_id]

    def get_chunks_for_documents(self, doc_ids: Iterable[str] | None = None) -> list[DocumentChunk]:
        if doc_ids is None:
            return list(self._chunks)
        allowed = set(doc_ids)
        return [c for c in self._chunks if c.doc_id in allowed]

    def _rebuild_index(self) -> None:
        if not self._use_faiss:
            return
        self._index = faiss.IndexFlatIP(self.dimension)
        if len(self._vectors) > 0:
            self._index.add(self._vectors)

    def add_document(
        self,
        doc_info: DocumentInfo,
        chunks: list[DocumentChunk],
        embeddings: np.ndarray,
    ) -> None:
        """Add a processed document and its chunk embeddings to the store."""
        if doc_info.doc_id in self._documents:
            return

        self._documents[doc_info.doc_id] = doc_info
        if not chunks:
            return

        vecs = np.asarray(embeddings, dtype=np.float32)
        if vecs.ndim == 1:
            vecs = vecs.reshape(1, -1)

        if vecs.shape[1] != self.dimension:
            raise ValueError(
                f"Embedding dimension mismatch: expected {self.dimension}, got {vecs.shape[1]}"
            )
        if vecs.shape[0] != len(chunks):
            raise ValueError(
                f"Chunk count ({len(chunks)}) does not match embedding count ({vecs.shape[0]})."
            )

        self._chunks.extend(chunks)
        if len(self._vectors) == 0:
            self._vectors = vecs
        else:
            self._vectors = np.vstack([self._vectors, vecs])

        if self._use_faiss and self._index is not None:
            self._index.add(vecs)

    def remove_document(self, doc_id: str) -> bool:
        """Remove a document and all its chunks from the vector store."""
        if doc_id not in self._documents:
            return False

        del self._documents[doc_id]
        keep_indices = [i for i, c in enumerate(self._chunks) if c.doc_id != doc_id]
        self._chunks = [self._chunks[i] for i in keep_indices]
        if keep_indices:
            self._vectors = self._vectors[keep_indices]
        else:
            self._vectors = np.zeros((0, self.dimension), dtype=np.float32)
        self._rebuild_index()
        return True

    def clear(self) -> None:
        """Remove all documents and reset the index."""
        self._documents.clear()
        self._chunks.clear()
        self._vectors = np.zeros((0, self.dimension), dtype=np.float32)
        self._rebuild_index()

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 6,
        doc_ids_filter: list[str] | None = None,
        min_score: float = 0.0,
    ) -> list[RetrievedChunk]:
        """Search for top-k most similar chunks, optionally filtered by doc_ids."""
        if len(self._chunks) == 0 or len(self._vectors) == 0:
            return []

        q = np.asarray(query_vector, dtype=np.float32)
        if q.ndim == 1:
            q = q.reshape(1, -1)

        allowed = set(doc_ids_filter) if doc_ids_filter else None
        fetch_k = len(self._chunks) if allowed is not None else min(top_k, len(self._chunks))

        if self._use_faiss and self._index is not None:
            raw_scores, raw_indices = self._index.search(q, fetch_k)
            score_pairs = zip(raw_scores[0], raw_indices[0])
        else:
            sims = (self._vectors @ q.T).ravel()
            order = np.argsort(sims)[::-1][:fetch_k]
            score_pairs = ((float(sims[i]), int(i)) for i in order)

        results: list[RetrievedChunk] = []
        for score, idx in score_pairs:
            if idx < 0 or idx >= len(self._chunks):
                continue
            sim = float(max(0.0, min(1.0, score)))
            if sim < min_score:
                continue
            chunk = self._chunks[idx]
            if allowed is not None and chunk.doc_id not in allowed:
                continue
            results.append(RetrievedChunk(chunk=chunk, score=sim))
            if len(results) >= top_k:
                break
        return results

    def search_balanced(
        self,
        query_vector: np.ndarray,
        top_k: int = 6,
        doc_ids_filter: list[str] | None = None,
        min_score: float = 0.0,
    ) -> list[RetrievedChunk]:
        """
        Multi-document balanced retrieval:
        Ensures multiple active documents contribute relevant chunks when comparing or querying across PDFs,
        while still ranking by similarity score.
        """
        active_doc_ids = (
            [d for d in doc_ids_filter if d in self._documents]
            if doc_ids_filter
            else [
                d_id
                for d_id, d in self._documents.items()
                if d.status == DocumentStatus.READY and d.chunk_count > 0
            ]
        )
        if len(active_doc_ids) <= 1:
            return self.search(
                query_vector=query_vector,
                top_k=top_k,
                doc_ids_filter=active_doc_ids or doc_ids_filter,
                min_score=min_score,
            )

        per_doc_k = max(2, min(4, top_k))
        selected: dict[str, RetrievedChunk] = {}
        for d_id in active_doc_ids:
            doc_hits = self.search(
                query_vector=query_vector,
                top_k=per_doc_k,
                doc_ids_filter=[d_id],
                min_score=min_score,
            )
            for hit in doc_hits:
                selected[hit.chunk.chunk_id] = hit

        global_hits = self.search(
            query_vector=query_vector,
            top_k=top_k,
            doc_ids_filter=active_doc_ids,
            min_score=min_score,
        )
        for hit in global_hits:
            selected[hit.chunk.chunk_id] = hit

        ranked = sorted(selected.values(), key=lambda r: r.score, reverse=True)
        return ranked[:top_k]

    def save(self, directory: Path) -> None:
        """Persist index, chunks, and document metadata to disk."""
        directory.mkdir(parents=True, exist_ok=True)
        if self._use_faiss and self._index is not None:
            faiss.write_index(self._index, str(directory / "index.faiss"))

        docs_payload = {}
        for doc_id, d in self._documents.items():
            docs_payload[doc_id] = {
                "doc_id": d.doc_id,
                "file_name": d.file_name,
                "file_size_bytes": d.file_size_bytes,
                "page_count": d.page_count,
                "chunk_count": d.chunk_count,
                "status": d.status.value,
                "status_message": d.status_message,
                "uploaded_at": d.uploaded_at,
                "pages": [
                    {"page_number": p.page_number, "text": p.text, "char_count": p.char_count}
                    for p in d.pages
                ],
            }

        chunks_payload = [
            {
                "chunk_id": c.chunk_id,
                "doc_id": c.doc_id,
                "doc_name": c.doc_name,
                "page_number": c.page_number,
                "chunk_index": c.chunk_index,
                "text": c.text,
                "char_count": c.char_count,
            }
            for c in self._chunks
        ]

        metadata = {
            "dimension": self.dimension,
            "documents": docs_payload,
            "chunks": chunks_payload,
        }
        (directory / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        np.save(directory / "vectors.npy", self._vectors)

    @classmethod
    def load(cls, directory: Path) -> VectorStore | None:
        """Load persisted VectorStore from disk if present and valid."""
        meta_path = directory / "metadata.json"
        vec_path = directory / "vectors.npy"
        if not (meta_path.exists() and vec_path.exists()):
            return None

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        store = cls(dimension=int(meta["dimension"]))
        for doc_id, d in meta["documents"].items():
            pages = [
                PageText(
                    page_number=p["page_number"],
                    text=p["text"],
                    char_count=p["char_count"],
                )
                for p in d.get("pages", [])
            ]
            store._documents[doc_id] = DocumentInfo(
                doc_id=d["doc_id"],
                file_name=d["file_name"],
                file_size_bytes=d["file_size_bytes"],
                page_count=d["page_count"],
                chunk_count=d["chunk_count"],
                status=DocumentStatus(d["status"]),
                status_message=d.get("status_message", ""),
                uploaded_at=d.get("uploaded_at", ""),
                pages=pages,
            )
        store._chunks = [
            DocumentChunk(
                chunk_id=c["chunk_id"],
                doc_id=c["doc_id"],
                doc_name=c["doc_name"],
                page_number=c["page_number"],
                chunk_index=c["chunk_index"],
                text=c["text"],
                char_count=c["char_count"],
            )
            for c in meta["chunks"]
        ]
        store._vectors = np.load(vec_path).astype(np.float32)
        idx_path = directory / "index.faiss"
        if store._use_faiss and idx_path.exists():
            store._index = faiss.read_index(str(idx_path))
        else:
            store._rebuild_index()
        return store
