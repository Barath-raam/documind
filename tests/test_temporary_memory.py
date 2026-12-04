"""Comprehensive tests for Temporary Document Memory, Query Routing, and Hybrid Retrieval."""

from __future__ import annotations

from pathlib import Path

import pymupdf

from src.embeddings import LocalHashingEmbeddingProvider
from src.memory_builder import DocumentMemoryStore, build_document_memory
from src.models import QueryType
from src.pdf_processor import process_pdf
from src.query_router import route_query
from src.rag_engine import INSUFFICIENT_INFO_MESSAGE, RAGEngine
from src.vector_store import VectorStore


class _MemoryVerifyingLLM:
    """Stub LLM that echoes grounded context from the prompt without inventing facts."""

    is_configured = True

    def chat(
        self,
        system_prompt: str,
        messages: list[dict[str, str]],
        temperature: float = 0.1,
    ) -> str:
        user_msg = messages[-1]["content"]
        # Cite [1] and [2] when multiple excerpts are provided
        cite_tags = "[1][2]" if "[2] Document:" in user_msg else "[1]"
        if "Temporary Document Memory" in user_msg:
            mem_block = user_msg.split("Original Document Excerpts:")[0]
            return f"Based on the document {cite_tags}:\n{mem_block.strip()}"
        return f"Based on the retrieved excerpt {cite_tags}, the requested details are present in the document."

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
    ) -> str:
        # Return original latest question for query contextualization
        if "Latest question:" in user_prompt:
            return user_prompt.split("Latest question:")[-1].strip()
        return "Summary"


def _build_sih_like_pdf() -> tuple[bytes, int, int, set[str]]:
    """
    Generate a 9-page Smart India Hackathon-style PDF with 45 numbered problem statements
    (5 statements per page). Returns (pdf_bytes, hw_count, sw_count, org_set).
    """
    orgs = [
        "Ministry of Health and Family Welfare",
        "Ministry of Road Transport and Highways",
        "Ministry of Agriculture and Farmers Welfare",
        "Indian Space Research Organisation",
        "Ministry of Power",
    ]
    hw_count = 0
    sw_count = 0
    used_orgs: set[str] = set()

    doc = pymupdf.open()
    stmt_num = 1
    for page_idx in range(9):
        page = doc.new_page()
        lines = [f"SMART INDIA HACKATHON PROBLEM STATEMENTS - PAGE {page_idx + 1}", ""]
        for _ in range(5):
            is_hw = (stmt_num % 3 == 0)
            cat = "Hardware" if is_hw else "Software"
            if is_hw:
                hw_count += 1
            else:
                sw_count += 1
            org = orgs[(stmt_num - 1) % len(orgs)]
            used_orgs.add(org)

            if stmt_num == 10:
                title = "AI-Driven Rural Healthcare Triage System"
                desc = "Optimize patient triage in rural healthcare clinics using offline diagnostics."
            elif stmt_num == 20:
                title = "Smart Traffic Congestion & Ambulance Routing"
                desc = "Reduce emergency healthcare ambulance delays across urban transportation corridors."
            elif stmt_num == 40:
                title = "Autonomous Solar Microgrid Fault Detector"
                desc = "Detect microgrid voltage anomalies in remote villages in real time."
            elif stmt_num % 7 == 0:
                title = f"Telemedicine & Healthcare Monitoring Node {stmt_num}"
                desc = "Enable continuous remote healthcare vitals tracking for elderly patients."
            else:
                title = f"Digital Infrastructure Challenge {stmt_num}"
                desc = f"Improve operational efficiency for {org} under {cat} track."

            lines.append(f"{stmt_num}. {title}")
            lines.append(f"Category: {cat} | Organization: {org}")
            lines.append(desc)
            lines.append("")
            stmt_num += 1

        page.insert_text((40, 45), "\n".join(lines), fontsize=9)

    data = doc.tobytes()
    doc.close()
    return data, hw_count, sw_count, used_orgs


def _build_secondary_pdf() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text(
        (50, 50),
        "1. Quantum Cryptography Key Distribution\n"
        "Category: Software | Organization: National Quantum Lab\n"
        "Implement post-quantum TLS key exchange for banking networks.",
        fontsize=10,
    )
    data = doc.tobytes()
    doc.close()
    return data


def test_temporary_memory_pipeline_and_all_query_types(tmp_path: Path) -> None:
    pdf_bytes, expected_hw, expected_sw, expected_orgs = _build_sih_like_pdf()
    assert expected_hw == 15
    assert expected_sw == 30

    doc_info, chunks = process_pdf("sih_problems.pdf", pdf_bytes, chunk_size=900, chunk_overlap=100)
    embedder = LocalHashingEmbeddingProvider(n_features=256)
    store = VectorStore(dimension=embedder.dimension)
    store.add_document(doc_info, chunks, embedder.embed_documents([c.text for c in chunks]))

    mem_store = DocumentMemoryStore()
    memory = build_document_memory(doc_info, chunks, llm_client=None)
    mem_store.add_memory(memory)

    # 1. Exact numbered statement retrieval ("What is the 40th statement?")
    plan_40 = route_query("What is the 40th statement?")
    assert plan_40.query_type == QueryType.EXACT_LOOKUP
    assert plan_40.target_numbers == [40]

    engine = RAGEngine(
        vector_store=store,
        embedder=embedder,
        llm_client=_MemoryVerifyingLLM(),  # type: ignore[arg-type]
        memory_store=mem_store,
        top_k=6,
        min_similarity_score=0.15,
    )
    reply_40 = engine.answer_question("What is the 40th statement?")
    assert reply_40.is_grounded is True
    assert "Autonomous Solar Microgrid Fault Detector" in reply_40.content
    assert any(c.doc_name == "sih_problems.pdf" and c.page_number == 8 for c in reply_40.citations)

    # 2. Numerical counting questions (Hardware & Software counts + Organizations)
    plan_hw = route_query("How many hardware problems are there?")
    assert plan_hw.query_type == QueryType.NUMERICAL_COUNT
    bundle_hw = engine.retrieve_bundle("How many hardware problems are there?")
    assert bundle_hw.verified_counts["total_statements"] == 45
    assert bundle_hw.verified_counts["category_counts"]["Hardware"] == expected_hw
    assert bundle_hw.verified_counts["category_counts"]["Software"] == expected_sw

    bundle_orgs = engine.retrieve_bundle("Which organizations submitted problem statements?")
    for org in expected_orgs:
        assert org in bundle_orgs.memory_context

    # 3 & 4. Multi-page & multi-section topic summary ("Summarize healthcare-related problems")
    plan_hc = route_query("Summarize healthcare-related problems.")
    assert plan_hc.query_type == QueryType.SUMMARY
    bundle_hc = engine.retrieve_bundle("Summarize healthcare-related problems.")
    assert len(bundle_hc.matched_statements) >= 4
    assert len({s.page_number for s in bundle_hc.matched_statements}) >= 2

    # 5. Comparison between two statements ("Compare statement 10 and statement 20")
    plan_cmp = route_query("Compare statement 10 and statement 20")
    assert plan_cmp.query_type == QueryType.COMPARISON
    assert plan_cmp.target_numbers == [10, 20]
    reply_cmp = engine.answer_question("Compare statement 10 and statement 20")
    assert "AI-Driven Rural Healthcare Triage System" in reply_cmp.content
    assert "Smart Traffic Congestion & Ambulance Routing" in reply_cmp.content
    pages_cited = {c.page_number for c in reply_cmp.citations}
    assert 2 in pages_cited and 4 in pages_cited

    # 6. Unsupported question
    strict_engine = RAGEngine(
        vector_store=store,
        embedder=embedder,
        llm_client=_MemoryVerifyingLLM(),  # type: ignore[arg-type]
        memory_store=mem_store,
        top_k=6,
        min_similarity_score=0.95,
    )
    reply_unsup = strict_engine.answer_question("What is the boiling point of liquid helium?")
    assert reply_unsup.is_grounded is False
    assert reply_unsup.content == INSUFFICIENT_INFO_MESSAGE
    assert reply_unsup.citations == []

    # 7 & 8. Multiple PDF isolation
    sec_bytes = _build_secondary_pdf()
    sec_info, sec_chunks = process_pdf("quantum_doc.pdf", sec_bytes)
    store.add_document(sec_info, sec_chunks, embedder.embed_documents([c.text for c in sec_chunks]))
    mem_store.add_memory(build_document_memory(sec_info, sec_chunks, llm_client=None))

    isolated_bundle = engine.retrieve_bundle(
        "What is the 1st statement?",
        doc_ids_filter=[sec_info.doc_id],
    )
    assert all(s.doc_name == "quantum_doc.pdf" for s in isolated_bundle.matched_statements)
    assert all(c.chunk.doc_name == "quantum_doc.pdf" for c in isolated_bundle.chunks)

    # 9. Temporary memory reuse & persistence
    assert mem_store.has_memory(doc_info.doc_id) is True
    mem_store.save(tmp_path)
    loaded_mem_store = DocumentMemoryStore.load(tmp_path)
    assert loaded_mem_store.has_memory(doc_info.doc_id) is True
    assert len(loaded_mem_store.get_memory(doc_info.doc_id).statements) == 45  # type: ignore[union-attr]

    # 10. Memory invalidation after document removal
    assert loaded_mem_store.remove_memory(doc_info.doc_id) is True
    assert loaded_mem_store.has_memory(doc_info.doc_id) is False
    loaded_mem_store.save(tmp_path)
    reloaded = DocumentMemoryStore.load(tmp_path)
    assert reloaded.has_memory(doc_info.doc_id) is False
    assert reloaded.has_memory(sec_info.doc_id) is True
