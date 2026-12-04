"""Retrieval-Augmented Generation (RAG) engine with Temporary Document Memory, Query Routing, and Hybrid Retrieval."""

from __future__ import annotations

import re

from src.context_assembler import ContextAssembler
from src.embeddings import EmbeddingProvider
from src.hybrid_retriever import HybridRetriever, RetrievalBundle
from src.llm_client import LLMClient
from src.memory_builder import DocumentMemoryStore
from src.models import ChatMessage, Citation, RetrievedChunk
from src.query_router import route_query
from src.vector_store import VectorStore

INSUFFICIENT_INFO_MESSAGE = (
    "I couldn't find sufficient information about this in your uploaded documents."
)

RAG_SYSTEM_PROMPT = f"""You are DocuMind AI, an accurate, strictly grounded document intelligence assistant.

CRITICAL RULES:
1. Answer the user's question using ONLY the Temporary Document Memory records and the numbered original document excerpts provided below.
2. Do NOT use outside knowledge, assumptions, or unstated facts.
3. Verify claims against the original document excerpts and cite supporting excerpts inline using the exact bracketed source number(s), e.g., [1] or [1][3].
4. For numerical/counting questions, use the verified full-document counts from Temporary Document Memory and distinguish explicitly stated values from calculated counts.
5. For exact numbered lookups or comparisons, focus on the exact numbered entry/entries and include their document name and page number.
6. When multiple documents are present, clearly identify which document supports each part of your answer.
7. If the provided context does NOT contain sufficient information to answer the question, respond with EXACTLY:
{INSUFFICIENT_INFO_MESSAGE}
8. Never fabricate document names, page numbers, statistics, or quotes."""


def _make_excerpt(text: str, max_len: int = 240) -> str:
    """Create a clean, readable excerpt from a chunk."""
    clean = " ".join(text.split())
    if len(clean) <= max_len:
        return clean
    truncated = clean[:max_len].rsplit(" ", 1)[0]
    return f"{truncated}..."


def _extract_used_citation_indices(answer: str, max_index: int) -> list[int]:
    """Extract unique 1-based citation indices [n] that actually exist in retrieved chunks."""
    matches = re.findall(r"\[(\d+)\]", answer)
    seen: set[int] = set()
    ordered: list[int] = []
    for m in matches:
        idx = int(m)
        if 1 <= idx <= max_index and idx not in seen:
            seen.add(idx)
            ordered.append(idx)
    return ordered


def _is_refusal(answer: str) -> bool:
    """Check whether the model returned the insufficient-information refusal."""
    normalized = answer.strip().lower()
    target = INSUFFICIENT_INFO_MESSAGE.lower()
    return target in normalized or normalized.startswith("i couldn't find sufficient information")


class RAGEngine:
    """Orchestrates query routing, hybrid retrieval (Memory + Vector + BM25), and grounded generation."""

    def __init__(
        self,
        vector_store: VectorStore,
        embedder: EmbeddingProvider,
        llm_client: LLMClient,
        memory_store: DocumentMemoryStore | None = None,
        top_k: int = 6,
        min_similarity_score: float = 0.22,
    ) -> None:
        self.vector_store = vector_store
        self.embedder = embedder
        self.llm_client = llm_client
        self.memory_store = memory_store or DocumentMemoryStore()
        self.top_k = top_k
        self.min_similarity_score = min_similarity_score
        self.hybrid_retriever = HybridRetriever(
            vector_store=vector_store,
            embedder=embedder,
            memory_store=self.memory_store,
            top_k=top_k,
            min_similarity_score=min_similarity_score,
        )
        self.context_assembler = ContextAssembler()

    def contextualize_query(
        self,
        question: str,
        chat_history: list[ChatMessage],
    ) -> str:
        """
        Rewrite a follow-up question into a standalone search query using recent conversation history.
        """
        recent = [m for m in chat_history[-6:] if m.role in ("user", "assistant")]
        if not recent or not self.llm_client.is_configured:
            return question

        history_text = "\n".join(
            f"{m.role.upper()}: {m.content[:400]}" for m in recent
        )
        system = (
            "Rewrite the latest user question into a concise, standalone search query "
            "using the conversation history for coreference resolution. "
            "Return ONLY the standalone query text, with no explanation."
        )
        user = f"Conversation history:\n{history_text}\n\nLatest question: {question}"
        try:
            rewritten = self.llm_client.generate(system, user, temperature=0.0)
            return rewritten if rewritten else question
        except Exception:
            return question

    def retrieve_bundle(
        self,
        query: str,
        doc_ids_filter: list[str] | None = None,
    ) -> RetrievalBundle:
        """Route the query and execute hybrid retrieval across Memory, VectorStore, and BM25."""
        plan = route_query(query)
        if self.vector_store.total_chunks == 0 and not self.memory_store.get_memories(doc_ids_filter):
            return RetrievalBundle(query_plan=plan)
        return self.hybrid_retriever.retrieve(
            query=query,
            plan=plan,
            doc_ids_filter=doc_ids_filter,
        )

    def retrieve(
        self,
        query: str,
        doc_ids_filter: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Backward-compatible chunk retrieval helper."""
        return self.retrieve_bundle(query, doc_ids_filter=doc_ids_filter).chunks

    def answer_question(
        self,
        question: str,
        chat_history: list[ChatMessage] | None = None,
        doc_ids_filter: list[str] | None = None,
    ) -> ChatMessage:
        """
        Execute full RAG pipeline: contextualize -> route -> hybrid retrieve -> generate -> verify citations.
        """
        history = chat_history or []
        searched_docs = [
            self.vector_store.documents[d].file_name
            for d in (doc_ids_filter or list(self.vector_store.documents.keys()))
            if d in self.vector_store.documents
        ]

        search_query = self.contextualize_query(question, history)
        bundle = self.retrieve_bundle(search_query, doc_ids_filter=doc_ids_filter)
        retrieved = bundle.chunks
        scoped_memories = self.memory_store.get_memories(doc_ids_filter)
        assembled = self.context_assembler.assemble(bundle, scoped_memories)

        if not assembled.has_evidence:
            return ChatMessage(
                role="assistant",
                content=INSUFFICIENT_INFO_MESSAGE,
                citations=[],
                is_grounded=False,
                searched_docs=searched_docs,
            )

        context_str = assembled.excerpts_block if assembled.excerpts_block else "None"

        memory_section = ""
        if assembled.memory_block:
            memory_section = (
                f"Hierarchical Temporary Document Memory (Query Intent: {bundle.query_plan.query_type.value}):\n"
                f"{assembled.memory_block}\n\n===\n\n"
            )

        messages_payload: list[dict[str, str]] = []
        for msg in history[-6:]:
            messages_payload.append({"role": msg.role, "content": msg.content})

        user_prompt = (
            f"{memory_section}"
            f"Original Document Excerpts:\n\n{context_str}\n\n"
            f"---\n\nUser Question: {question}\n\n"
            "Provide a clear, verified answer grounded in the Temporary Document Memory and original excerpts above, "
            "with inline citations [1], [2], etc."
        )
        messages_payload.append({"role": "user", "content": user_prompt})

        answer_text = self.llm_client.chat(
            system_prompt=RAG_SYSTEM_PROMPT,
            messages=messages_payload,
            temperature=0.1,
        )

        if _is_refusal(answer_text):
            return ChatMessage(
                role="assistant",
                content=INSUFFICIENT_INFO_MESSAGE,
                citations=[],
                is_grounded=False,
                searched_docs=searched_docs,
            )

        used_indices = _extract_used_citation_indices(answer_text, len(retrieved))
        if not used_indices and retrieved:
            used_indices = list(range(1, min(4, len(retrieved) + 1)))

        citations: list[Citation] = []
        for idx in used_indices:
            item = retrieved[idx - 1]
            c = item.chunk
            citations.append(
                Citation(
                    citation_id=idx,
                    doc_name=c.doc_name,
                    page_number=c.page_number,
                    excerpt=_make_excerpt(c.text),
                    full_text=c.text,
                    score=item.score,
                    doc_id=c.doc_id,
                    chunk_id=c.chunk_id,
                )
            )

        return ChatMessage(
            role="assistant",
            content=answer_text,
            citations=citations,
            is_grounded=True,
            searched_docs=searched_docs,
        )
