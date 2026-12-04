"""Advanced document intelligence features: summarization, key points, glossary, FAQs, and quizzes."""

from __future__ import annotations

import json
import re
from typing import Any

from src.llm_client import LLMClient
from src.models import DocumentChunk, FAQItem, GlossaryTerm, QuizQuestion


def _sample_representative_chunks(
    chunks: list[DocumentChunk],
    max_chars: int = 16000,
) -> list[DocumentChunk]:
    """Select evenly distributed chunks across documents/pages within a character budget."""
    if not chunks:
        return []

    total_chars = sum(c.char_count for c in chunks)
    if total_chars <= max_chars:
        return chunks

    step = max(1, len(chunks) // 16)
    sampled: list[DocumentChunk] = []
    used_chars = 0
    for idx in range(0, len(chunks), step):
        c = chunks[idx]
        if used_chars + c.char_count > max_chars and sampled:
            break
        sampled.append(c)
        used_chars += c.char_count
    return sampled


def _format_chunks_for_prompt(chunks: list[DocumentChunk]) -> str:
    return "\n\n---\n\n".join(
        f"[Document: {c.doc_name} | Page {c.page_number}]\n{c.text}"
        for c in chunks
    )


def _parse_json_payload(raw_text: str) -> Any:
    """Parse JSON from LLM output, stripping optional markdown code fences."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    return json.loads(cleaned)


def summarize_documents(chunks: list[DocumentChunk], llm_client: LLMClient) -> str:
    """Generate a structured, page-cited executive summary."""
    sampled = _sample_representative_chunks(chunks)
    if not sampled:
        return "No document content available to summarize."

    context = _format_chunks_for_prompt(sampled)
    system = (
        "You are an expert document analyst. Create a clear, well-structured executive summary "
        "grounded strictly in the provided document excerpts. Include document names and page numbers "
        "(e.g., `(DocName, p. 3)`) for key sections. Do not invent any facts."
    )
    user = (
        f"Document excerpts:\n\n{context}\n\n"
        "Provide:\n"
        "1. **Overview** (2-3 sentences)\n"
        "2. **Main Themes & Sections** (concise bullet points with source & page citations)\n"
        "3. **Conclusions / Takeaways**"
    )
    return llm_client.generate(system, user, temperature=0.15)


def extract_key_points(chunks: list[DocumentChunk], llm_client: LLMClient) -> str:
    """Extract the most important key points with document and page references."""
    sampled = _sample_representative_chunks(chunks)
    if not sampled:
        return "No document content available."

    context = _format_chunks_for_prompt(sampled)
    system = (
        "You are an expert research assistant. Extract the 8-12 most important key points "
        "strictly from the provided document excerpts. Every bullet point must end with its "
        "source citation `(Document Name, Page X)`. Do not fabricate information."
    )
    user = f"Document excerpts:\n\n{context}\n\nList the key points clearly as numbered bullets."
    return llm_client.generate(system, user, temperature=0.1)


def extract_glossary(
    chunks: list[DocumentChunk],
    llm_client: LLMClient,
    max_terms: int = 10,
) -> list[GlossaryTerm]:
    """Extract important terms and their definitions grounded in the documents."""
    sampled = _sample_representative_chunks(chunks)
    if not sampled:
        return []

    context = _format_chunks_for_prompt(sampled)
    system = (
        "You extract key terminology and definitions strictly from provided document excerpts. "
        "Return valid JSON only with schema: "
        '{"terms": [{"term": "...", "definition": "...", "doc_name": "...", "page_number": 1}]}.'
    )
    user = (
        f"Document excerpts:\n\n{context}\n\n"
        f"Extract up to {max_terms} important terms and their definitions as stated in the text."
    )
    raw = llm_client.generate(system, user, temperature=0.1, json_mode=True)
    data = _parse_json_payload(raw)
    items = data.get("terms", []) if isinstance(data, dict) else []
    results: list[GlossaryTerm] = []
    for item in items:
        if not isinstance(item, dict) or not item.get("term"):
            continue
        results.append(
            GlossaryTerm(
                term=str(item["term"]).strip(),
                definition=str(item.get("definition", "")).strip(),
                doc_name=str(item.get("doc_name", sampled[0].doc_name)).strip(),
                page_number=int(item.get("page_number", 1)),
            )
        )
    return results


def generate_faqs(
    chunks: list[DocumentChunk],
    llm_client: LLMClient,
    count: int = 6,
) -> list[FAQItem]:
    """Generate grounded FAQs from the uploaded documents."""
    sampled = _sample_representative_chunks(chunks)
    if not sampled:
        return []

    context = _format_chunks_for_prompt(sampled)
    system = (
        "You generate helpful Frequently Asked Questions (FAQs) and answers strictly from the provided excerpts. "
        "Return valid JSON only with schema: "
        '{"faqs": [{"question": "...", "answer": "...", "doc_name": "...", "page_number": 1}]}.'
    )
    user = (
        f"Document excerpts:\n\n{context}\n\n"
        f"Generate {count} insightful FAQs with concise, accurate answers grounded in the text."
    )
    raw = llm_client.generate(system, user, temperature=0.2, json_mode=True)
    data = _parse_json_payload(raw)
    items = data.get("faqs", []) if isinstance(data, dict) else []
    results: list[FAQItem] = []
    for item in items:
        if not isinstance(item, dict) or not item.get("question"):
            continue
        results.append(
            FAQItem(
                question=str(item["question"]).strip(),
                answer=str(item.get("answer", "")).strip(),
                doc_name=str(item.get("doc_name", sampled[0].doc_name)).strip(),
                page_number=int(item.get("page_number", 1)),
            )
        )
    return results


def generate_quiz(
    chunks: list[DocumentChunk],
    llm_client: LLMClient,
    count: int = 5,
) -> list[QuizQuestion]:
    """Generate multiple-choice quiz questions grounded in document content."""
    sampled = _sample_representative_chunks(chunks)
    if not sampled:
        return []

    context = _format_chunks_for_prompt(sampled)
    system = (
        "You create multiple-choice comprehension quizzes strictly from the provided document excerpts. "
        "Each question must have exactly 4 options and 1 unambiguously correct answer. "
        "Return valid JSON only with schema: "
        '{"questions": [{"question": "...", "options": ["A", "B", "C", "D"], '
        '"correct_index": 0, "explanation": "...", "doc_name": "...", "page_number": 1}]}.'
    )
    user = (
        f"Document excerpts:\n\n{context}\n\n"
        f"Generate {count} multiple-choice questions testing understanding of the documents."
    )
    raw = llm_client.generate(system, user, temperature=0.2, json_mode=True)
    data = _parse_json_payload(raw)
    items = data.get("questions", []) if isinstance(data, dict) else []
    results: list[QuizQuestion] = []
    for item in items:
        if not isinstance(item, dict) or not item.get("question"):
            continue
        options = [str(o).strip() for o in item.get("options", [])][:4]
        if len(options) < 2:
            continue
        correct_idx = int(item.get("correct_index", 0))
        if not (0 <= correct_idx < len(options)):
            correct_idx = 0
        results.append(
            QuizQuestion(
                question=str(item["question"]).strip(),
                options=options,
                correct_index=correct_idx,
                explanation=str(item.get("explanation", "")).strip(),
                doc_name=str(item.get("doc_name", sampled[0].doc_name)).strip(),
                page_number=int(item.get("page_number", 1)),
            )
        )
    return results
