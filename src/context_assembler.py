"""Dedicated context assembly module combining Hierarchical Temporary Memory, structured facts, and original chunks."""

from __future__ import annotations

from dataclasses import dataclass

from src.hybrid_retriever import RetrievalBundle
from src.models import DocumentMemory, QueryType


@dataclass
class AssembledContext:
    """Structured prompt context assembled for grounded LLM answer generation."""

    memory_block: str
    excerpts_block: str
    has_evidence: bool


class ContextAssembler:
    """
    Combines:
    1. Relevant hierarchical temporary memory (or full memory for short documents)
    2. Exact structured facts / verified counts when available
    3. Original document chunks with document name and page metadata
    """

    def __init__(self, short_doc_max_pages: int = 4, short_doc_max_chars: int = 6000) -> None:
        self.short_doc_max_pages = short_doc_max_pages
        self.short_doc_max_chars = short_doc_max_chars

    def assemble(
        self,
        bundle: RetrievalBundle,
        memories: list[DocumentMemory],
    ) -> AssembledContext:
        chunks = bundle.chunks
        mem_sections: list[str] = []

        if bundle.memory_context:
            mem_sections.append(bundle.memory_context)

        # For short documents, include full detailed temporary memory if it fits within budget
        if memories and bundle.query_plan.query_type in (
            QueryType.GENERAL,
            QueryType.MULTI_SECTION,
            QueryType.SUMMARY,
            QueryType.SEMANTIC,
        ):
            short_mems = [
                m
                for m in memories
                if m.analyzed_pages <= self.short_doc_max_pages
                and len(m.master_summary) <= self.short_doc_max_chars
            ]
            if short_mems and len(short_mems) == len(memories):
                for m in short_mems:
                    if m.master_summary and m.master_summary not in bundle.memory_context:
                        mem_sections.append(
                            f"Detailed Temporary Memory ({m.doc_name}, {m.analyzed_pages} pages):\n"
                            f"{m.master_summary}"
                        )
                    if m.important_facts:
                        facts_str = "\n".join(f"- {f}" for f in m.important_facts[:10])
                        mem_sections.append(f"Key Facts ({m.doc_name}):\n{facts_str}")

        memory_block = "\n\n".join(part for part in mem_sections if part.strip())

        excerpt_blocks: list[str] = []
        for idx, item in enumerate(chunks, start=1):
            c = item.chunk
            excerpt_blocks.append(
                f"[{idx}] Document: {c.doc_name} | Page {c.page_number} | Relevance: {item.score:.2f}\n"
                f"{c.text}"
            )
        excerpts_block = "\n\n---\n\n".join(excerpt_blocks)

        has_evidence = bool(excerpt_blocks or memory_block)
        return AssembledContext(
            memory_block=memory_block,
            excerpts_block=excerpts_block,
            has_evidence=has_evidence,
        )
