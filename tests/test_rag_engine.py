"""Tests for RAGEngine citation verification, grounding, and refusal behavior."""

from __future__ import annotations

from src.embeddings import LocalHashingEmbeddingProvider
from src.models import DocumentChunk, DocumentInfo, DocumentStatus
from src.rag_engine import INSUFFICIENT_INFO_MESSAGE, RAGEngine
from src.vector_store import VectorStore


class _StubLLMClient:
    def __init__(self, response_text: str) -> None:
        self.response_text = response_text
        self.is_configured = True

    def chat(self, system_prompt: str, messages: list[dict[str, str]], temperature: float = 0.1) -> str:
        return self.response_text

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.0) -> str:
        return self.response_text


def _build_sample_store() -> tuple[VectorStore, LocalHashingEmbeddingProvider]:
    embedder = LocalHashingEmbeddingProvider(n_features=256)
    store = VectorStore(dimension=embedder.dimension)
    chunks = [
        DocumentChunk(
            chunk_id="d1_p2_c0",
            doc_id="d1",
            doc_name="policy.pdf",
            page_number=2,
            chunk_index=0,
            text="Employees receive 20 days of paid annual leave per calendar year.",
            char_count=65,
        )
    ]
    info = DocumentInfo(
        doc_id="d1",
        file_name="policy.pdf",
        file_size_bytes=500,
        page_count=2,
        chunk_count=1,
        status=DocumentStatus.READY,
    )
    store.add_document(info, chunks, embedder.embed_documents([c.text for c in chunks]))
    return store, embedder


def test_rag_verified_citations_and_no_fabrication() -> None:
    store, embedder = _build_sample_store()
    # Stub LLM cites [1] and also tries a non-existent [99]
    llm = _StubLLMClient("Employees receive 20 days of paid annual leave [1][99].")
    engine = RAGEngine(store, embedder, llm, top_k=3, min_similarity_score=0.05)  # type: ignore[arg-type]

    reply = engine.answer_question("How many days of paid annual leave do employees get?")
    assert reply.is_grounded is True
    assert len(reply.citations) == 1
    assert reply.citations[0].doc_name == "policy.pdf"
    assert reply.citations[0].page_number == 2


def test_rag_refusal_when_no_chunks_meet_threshold() -> None:
    store, embedder = _build_sample_store()
    llm = _StubLLMClient("Should not be called.")
    engine = RAGEngine(store, embedder, llm, top_k=3, min_similarity_score=0.99)  # type: ignore[arg-type]

    reply = engine.answer_question("What is the orbital period of Mars?")
    assert reply.is_grounded is False
    assert reply.content == INSUFFICIENT_INFO_MESSAGE
    assert reply.citations == []


def test_rag_refusal_when_llm_declines() -> None:
    store, embedder = _build_sample_store()
    llm = _StubLLMClient(INSUFFICIENT_INFO_MESSAGE)
    engine = RAGEngine(store, embedder, llm, top_k=3, min_similarity_score=0.05)  # type: ignore[arg-type]

    reply = engine.answer_question("What is the CEO's favorite color?")
    assert reply.is_grounded is False
    assert reply.content == INSUFFICIENT_INFO_MESSAGE
    assert reply.citations == []
