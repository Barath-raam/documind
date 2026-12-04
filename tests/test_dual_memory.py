"""End-to-end tests for Dual Document Memory Architecture and ContextAssembler."""

from __future__ import annotations

import pymupdf

from src.document_intelligence import summarize_documents
from src.embeddings import LocalHashingEmbeddingProvider
from src.memory_builder import DocumentMemoryStore, build_document_memory
from src.models import QueryType
from src.pdf_processor import process_pdf
from src.query_router import route_query
from src.rag_engine import RAGEngine
from src.vector_store import VectorStore
from tests.test_temporary_memory import _MemoryVerifyingLLM, _build_sih_like_pdf


def _build_short_pdf() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text(
        (50, 50),
        "RENEWABLE ENERGY MICROGRID REPORT\n"
        "Solar and battery microgrids reduced rural outages by 74% in 2025.\n"
        "Ministry of Power funded 12 pilot villages.",
        fontsize=10,
    )
    data = doc.tobytes()
    doc.close()
    return data


def test_dual_memory_general_multisection_semantic_and_executive_summary() -> None:
    # Large PDF (9 pages, 45 statements)
    pdf_bytes, expected_hw, expected_sw, expected_orgs = _build_sih_like_pdf()
    doc_info, chunks = process_pdf("sih_problems.pdf", pdf_bytes, chunk_size=900, chunk_overlap=100)
    embedder = LocalHashingEmbeddingProvider(n_features=256)
    store = VectorStore(dimension=embedder.dimension)
    store.add_document(doc_info, chunks, embedder.embed_documents([c.text for c in chunks]))

    mem_store = DocumentMemoryStore()
    mem_store.add_memory(build_document_memory(doc_info, chunks, llm_client=None))

    stub_llm = _MemoryVerifyingLLM()
    engine = RAGEngine(
        vector_store=store,
        embedder=embedder,
        llm_client=stub_llm,  # type: ignore[arg-type]
        memory_store=mem_store,
        top_k=6,
        min_similarity_score=0.22,
    )

    # 1. General question WITHOUT generating executive summary first
    plan_gen = route_query("What is this document about?")
    assert plan_gen.query_type == QueryType.GENERAL
    reply_gen = engine.answer_question("What is this document about?")
    assert reply_gen.is_grounded is True
    assert len(reply_gen.citations) >= 1
    assert "SMART INDIA HACKATHON" in reply_gen.content

    # 2. Multi-section question
    plan_multi = route_query("What are the major problems discussed throughout this document?")
    assert plan_multi.query_type == QueryType.MULTI_SECTION
    reply_multi = engine.answer_question("What are the major problems discussed throughout this document?")
    assert reply_multi.is_grounded is True
    assert len(reply_multi.citations) >= 1

    # 3. Semantic healthcare question
    plan_sem = route_query("Explain the healthcare-related problems.")
    assert plan_sem.query_type == QueryType.SEMANTIC
    reply_sem = engine.answer_question("Explain the healthcare-related problems.")
    assert reply_sem.is_grounded is True
    assert "Healthcare" in reply_sem.content or "healthcare" in reply_sem.content
    assert len(reply_sem.citations) >= 1

    # 4. Verify Memory B (Executive Summary) still works independently
    exec_summary = summarize_documents(chunks, stub_llm)  # type: ignore[arg-type]
    assert isinstance(exec_summary, str) and len(exec_summary) > 0

    # 5. Short PDF test (full detailed temporary memory fits in context)
    short_bytes = _build_short_pdf()
    short_info, short_chunks = process_pdf("microgrid_short.pdf", short_bytes)
    store.add_document(short_info, short_chunks, embedder.embed_documents([c.text for c in short_chunks]))
    mem_store.add_memory(build_document_memory(short_info, short_chunks, llm_client=None))

    reply_short = engine.answer_question(
        "What is this document about?",
        doc_ids_filter=[short_info.doc_id],
    )
    assert reply_short.is_grounded is True
    assert "74%" in reply_short.content or "microgrids" in reply_short.content.lower()
    assert reply_short.citations[0].doc_name == "microgrid_short.pdf"
