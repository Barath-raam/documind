"""Hybrid retrieval pipeline combining Temporary Document Memory, FAISS/Vector search, and BM25."""

from __future__ import annotations

from dataclasses import dataclass, field

from src.bm25_retriever import BM25Retriever
from src.embeddings import EmbeddingProvider
from src.memory_builder import DocumentMemoryStore
from src.models import (
    DocumentChunk,
    DocumentMemory,
    QueryType,
    RetrievedChunk,
    StructuredStatement,
)
from src.query_router import QueryPlan
from src.vector_store import VectorStore


@dataclass
class RetrievalBundle:
    """Combined evidence from Temporary Document Memory, Vector Search, and BM25."""

    query_plan: QueryPlan
    chunks: list[RetrievedChunk] = field(default_factory=list)
    matched_statements: list[StructuredStatement] = field(default_factory=list)
    memory_context: str = ""
    verified_counts: dict[str, int | dict[str, int] | list[str]] = field(default_factory=dict)


def _reciprocal_rank_fusion(
    vector_hits: list[RetrievedChunk],
    bm25_hits: list[RetrievedChunk],
    top_k: int,
    k_rrf: int = 60,
    vector_weight: float = 0.55,
    bm25_weight: float = 0.45,
) -> list[RetrievedChunk]:
    """Fuse vector similarity and BM25 keyword rankings using weighted RRF."""
    scores: dict[str, float] = {}
    chunk_map: dict[str, RetrievedChunk] = {}

    for rank, item in enumerate(vector_hits, start=1):
        cid = item.chunk.chunk_id
        scores[cid] = scores.get(cid, 0.0) + vector_weight * (1.0 / (k_rrf + rank))
        chunk_map[cid] = item

    for rank, item in enumerate(bm25_hits, start=1):
        cid = item.chunk.chunk_id
        scores[cid] = scores.get(cid, 0.0) + bm25_weight * (1.0 / (k_rrf + rank))
        if cid not in chunk_map or item.score > chunk_map[cid].score:
            chunk_map[cid] = item

    if not scores:
        return []

    max_rrf = max(scores.values()) or 1.0
    ranked_ids = sorted(scores.keys(), key=lambda cid: scores[cid], reverse=True)
    fused: list[RetrievedChunk] = []
    for cid in ranked_ids[:top_k]:
        orig = chunk_map[cid]
        # Preserve strong signal score for threshold checks while keeping RRF order
        blended_score = max(orig.score, min(1.0, scores[cid] / max_rrf))
        fused.append(RetrievedChunk(chunk=orig.chunk, score=blended_score))
    return fused


def _find_chunks_for_page(
    all_chunks: list[DocumentChunk],
    doc_name: str,
    page_number: int,
    must_contain: str = "",
) -> list[DocumentChunk]:
    """Locate original chunks on a specific page (optionally containing a target substring)."""
    page_chunks = [
        c
        for c in all_chunks
        if c.doc_name == doc_name and c.page_number == page_number
    ]
    if must_contain and page_chunks:
        needle = must_contain.lower()[:30]
        matching = [c for c in page_chunks if needle in c.text.lower()]
        if matching:
            return matching
    return page_chunks[:2]


def _select_relevant_sections(
    memories: list[DocumentMemory],
    keywords: list[str],
    max_sections: int = 6,
) -> list[tuple[str, str]]:
    """Select only relevant sections from memory (avoiding sending entire summaries unnecessarily)."""
    scored: list[tuple[int, str, str]] = []
    for mem in memories:
        for sec in mem.section_summaries:
            haystack = f"{sec.title} {sec.summary} {' '.join(sec.key_facts)}".lower()
            hits = sum(1 for kw in keywords if kw in haystack) if keywords else 1
            if hits > 0 or not keywords:
                block = (
                    f"[{mem.doc_name} | {sec.title} | pp. {sec.start_page}-{sec.end_page}]\n"
                    f"{sec.summary}"
                )
                scored.append((hits, mem.doc_name, block))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [(doc_name, block) for _, doc_name, block in scored[:max_sections]]


class HybridRetriever:
    """Combines Temporary Document Memory, FAISS/VectorStore, and BM25Okapi."""

    def __init__(
        self,
        vector_store: VectorStore,
        embedder: EmbeddingProvider,
        memory_store: DocumentMemoryStore | None = None,
        top_k: int = 6,
        min_similarity_score: float = 0.22,
    ) -> None:
        self.vector_store = vector_store
        self.embedder = embedder
        self.memory_store = memory_store or DocumentMemoryStore()
        self.bm25 = BM25Retriever()
        self.top_k = top_k
        self.min_similarity_score = min_similarity_score

    def retrieve(
        self,
        query: str,
        plan: QueryPlan,
        doc_ids_filter: list[str] | None = None,
    ) -> RetrievalBundle:
        """Execute intent-aware hybrid retrieval across Memory, VectorStore, and BM25."""
        all_scoped_chunks = self.vector_store.get_chunks_for_documents(doc_ids_filter)
        memories = self.memory_store.get_memories(doc_ids_filter)

        # 1. Vector similarity search
        query_vec = self.embedder.embed_query(query)
        vector_hits = self.vector_store.search_balanced(
            query_vector=query_vec,
            top_k=max(self.top_k, 8),
            doc_ids_filter=doc_ids_filter,
            min_score=0.0,
        )

        # 2. BM25 keyword search
        bm25_hits = self.bm25.search(
            query=query,
            chunks=all_scoped_chunks,
            top_k=max(self.top_k, 8),
            doc_ids_filter=doc_ids_filter,
        )

        # Fuse vector + BM25 rankings
        fused_chunks = _reciprocal_rank_fusion(
            vector_hits=vector_hits,
            bm25_hits=bm25_hits,
            top_k=max(self.top_k, 8),
        )

        # Filter out low-confidence noise for pure semantic queries when no memory matches
        strong_vector_hits = [
            h for h in vector_hits if h.score >= self.min_similarity_score
        ]

        bundle = RetrievalBundle(query_plan=plan)

        # 3. Intent-specific Temporary Document Memory retrieval
        if plan.query_type in (QueryType.EXACT_LOOKUP, QueryType.COMPARISON):
            matched_stmts: list[StructuredStatement] = []
            exact_chunks: dict[str, RetrievedChunk] = {}

            for mem in memories:
                for stmt in mem.statements:
                    if stmt.statement_number in plan.target_numbers:
                        matched_stmts.append(stmt)
                        page_chunks = _find_chunks_for_page(
                            all_scoped_chunks,
                            mem.doc_name,
                            stmt.page_number,
                            must_contain=stmt.title,
                        )
                        for pc in page_chunks:
                            exact_chunks[pc.chunk_id] = RetrievedChunk(chunk=pc, score=1.0)

            bundle.matched_statements = matched_stmts
            if matched_stmts:
                mem_lines = [
                    f"Statement #{s.statement_number} ({s.doc_name}, Page {s.page_number}):\n"
                    f"  Title: {s.title}\n"
                    f"  Category: {s.category or 'N/A'} | Organization: {s.organization or 'N/A'}\n"
                    f"  Description: {s.description}"
                    for s in matched_stmts
                ]
                bundle.memory_context = "\n\n".join(mem_lines)

            # Merge exact page chunks first, then fused chunks
            merged = list(exact_chunks.values())
            seen_ids = set(exact_chunks.keys())
            for fc in fused_chunks:
                if fc.chunk.chunk_id not in seen_ids:
                    merged.append(fc)
                    seen_ids.add(fc.chunk.chunk_id)
            bundle.chunks = merged[: max(self.top_k, len(exact_chunks) + 2)]
            return bundle

        if plan.query_type == QueryType.NUMERICAL_COUNT:
            all_stmts = [s for m in memories for s in m.statements]
            all_orgs: list[str] = []
            seen_orgs: set[str] = set()
            for m in memories:
                for org in m.organizations:
                    if org not in seen_orgs:
                        seen_orgs.add(org)
                        all_orgs.append(org)

            cat_counts: dict[str, int] = {}
            for s in all_stmts:
                if s.category:
                    cat_counts[s.category] = cat_counts.get(s.category, 0) + 1

            bundle.verified_counts = {
                "total_statements": len(all_stmts),
                "category_counts": cat_counts,
                "unique_organizations_count": len(all_orgs),
                "organizations": all_orgs,
            }

            mem_parts: list[str] = []
            if all_stmts:
                mem_parts.append(
                    f"Verified Extracted Record Counts (computed across all analyzed pages): "
                    f"Total Statements = {len(all_stmts)}; Category Breakdown = {cat_counts}; "
                    f"Unique Organizations = {len(all_orgs)}."
                )
            if plan.category_filter:
                matching = [
                    s for s in all_stmts if s.category.lower() == plan.category_filter.lower()
                ]
                bundle.matched_statements = matching
                if matching:
                    sample_list = "; ".join(
                        f"#{s.statement_number} {s.title} (p. {s.page_number})"
                        for s in matching[:15]
                    )
                    mem_parts.append(
                        f"Matched {len(matching)} '{plan.category_filter}' statements. "
                        f"Examples: {sample_list}"
                    )
            if plan.asks_about_organizations and all_orgs:
                mem_parts.append(f"Extracted Organizations ({len(all_orgs)}): {', '.join(all_orgs[:40])}")

            for m in memories:
                stated_stats = [st for st in m.statistics if not st.is_calculated]
                if stated_stats:
                    mem_parts.append(
                        f"Explicitly Stated Statistics in {m.doc_name}: "
                        + "; ".join(f"{st.label}: {st.value} (p. {st.page_number})" for st in stated_stats[:10])
                    )

            bundle.memory_context = "\n\n".join(mem_parts)

            # Attach supporting original chunks from matching pages
            supporting: dict[str, RetrievedChunk] = {}
            for s in bundle.matched_statements[:6]:
                for pc in _find_chunks_for_page(all_scoped_chunks, s.doc_name, s.page_number, s.title):
                    supporting[pc.chunk_id] = RetrievedChunk(chunk=pc, score=0.95)
            for fc in fused_chunks:
                if fc.chunk.chunk_id not in supporting:
                    supporting[fc.chunk.chunk_id] = fc
            bundle.chunks = list(supporting.values())[: max(self.top_k, 8)]
            return bundle

        if plan.query_type in (QueryType.GENERAL, QueryType.MULTI_SECTION, QueryType.SUMMARY):
            sec_blocks = _select_relevant_sections(memories, plan.topic_keywords, max_sections=8)
            mem_parts = []
            if plan.query_type == QueryType.GENERAL or not plan.topic_keywords:
                for m in memories:
                    mem_parts.append(f"Master Summary ({m.doc_name}):\n{m.master_summary}")
                    if m.headings:
                        mem_parts.append(f"Document Headings ({m.doc_name}): {', '.join(m.headings[:15])}")
                    if m.organizations:
                        mem_parts.append(f"Key Organizations ({m.doc_name}): {', '.join(m.organizations[:15])}")
                if plan.query_type == QueryType.MULTI_SECTION:
                    for _, block in sec_blocks:
                        mem_parts.append(block)
            else:
                for _, block in sec_blocks:
                    mem_parts.append(block)
                topic_stmts = [
                    s
                    for m in memories
                    for s in m.statements
                    if any(kw in f"{s.title} {s.description} {s.category}".lower() for kw in plan.topic_keywords)
                ]
                bundle.matched_statements = topic_stmts
                if topic_stmts:
                    mem_parts.append(
                        "Matching Structured Entries:\n"
                        + "\n".join(
                            f"- #{s.statement_number} {s.title} ({s.doc_name}, p. {s.page_number}): {s.description[:180]}"
                            for s in topic_stmts[:12]
                        )
                    )
            bundle.memory_context = "\n\n".join(mem_parts)

            # Ensure broad/general questions always have representative original chunks across pages
            if fused_chunks and plan.topic_keywords:
                bundle.chunks = fused_chunks[: self.top_k]
            elif all_scoped_chunks:
                step = max(1, len(all_scoped_chunks) // max(1, self.top_k))
                sampled = [
                    RetrievedChunk(chunk=all_scoped_chunks[i], score=0.85)
                    for i in range(0, len(all_scoped_chunks), step)
                ][: self.top_k]
                bundle.chunks = sampled
            return bundle

        # Default: SEMANTIC
        # Use hierarchical memory to identify relevant sections, then retrieve original passages
        mem_parts = []
        if plan.asks_about_organizations:
            orgs = [org for m in memories for org in m.organizations]
            if orgs:
                mem_parts.append(f"Organizations in Documents: {', '.join(dict.fromkeys(orgs))}")

        sec_blocks = _select_relevant_sections(memories, plan.topic_keywords, max_sections=4)
        for _, block in sec_blocks:
            mem_parts.append(block)

        topic_stmts = [
            s
            for m in memories
            for s in m.statements
            if plan.topic_keywords
            and any(kw in f"{s.title} {s.description} {s.category}".lower() for kw in plan.topic_keywords)
        ]
        if topic_stmts:
            bundle.matched_statements = topic_stmts
            mem_parts.append(
                "Relevant Structured Entries:\n"
                + "\n".join(
                    f"- #{s.statement_number} {s.title} ({s.doc_name}, p. {s.page_number}): {s.description[:180]}"
                    for s in topic_stmts[:8]
                )
            )
        bundle.memory_context = "\n\n".join(mem_parts)

        if not strong_vector_hits and not bm25_hits and not plan.asks_about_organizations and not topic_stmts:
            bundle.chunks = []
        else:
            supporting: dict[str, RetrievedChunk] = {}
            for s in topic_stmts[:4]:
                for pc in _find_chunks_for_page(all_scoped_chunks, s.doc_name, s.page_number, s.title):
                    supporting[pc.chunk_id] = RetrievedChunk(chunk=pc, score=0.92)
            for fc in fused_chunks:
                if fc.chunk.chunk_id not in supporting:
                    supporting[fc.chunk.chunk_id] = fc
            bundle.chunks = list(supporting.values())[: self.top_k]
        return bundle
