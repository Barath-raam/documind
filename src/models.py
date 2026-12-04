"""Core domain models for DocuMind AI."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


class DocumentStatus(str, Enum):
    READY = "ready"
    SCANNED = "scanned"
    EMPTY = "empty"
    CORRUPTED = "corrupted"
    ERROR = "error"


@dataclass
class PageText:
    """Extracted text for a single PDF page."""

    page_number: int  # 1-indexed
    text: str
    char_count: int


@dataclass
class DocumentChunk:
    """A chunk of text from a PDF with full source metadata."""

    chunk_id: str
    doc_id: str
    doc_name: str
    page_number: int  # 1-indexed
    chunk_index: int
    text: str
    char_count: int


@dataclass
class DocumentInfo:
    """Metadata and processing status for an uploaded PDF."""

    doc_id: str  # SHA-256 content hash (first 16 chars)
    file_name: str
    file_size_bytes: int
    page_count: int
    chunk_count: int
    status: DocumentStatus
    status_message: str = ""
    uploaded_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    pages: list[PageText] = field(default_factory=list, repr=False)


@dataclass
class RetrievedChunk:
    """A document chunk returned by vector similarity search."""

    chunk: DocumentChunk
    score: float  # Normalized similarity score in [0, 1]


@dataclass
class Citation:
    """Verified source citation grounded in a retrieved chunk."""

    citation_id: int
    doc_name: str
    page_number: int
    excerpt: str
    full_text: str
    score: float
    doc_id: str = ""
    chunk_id: str = ""


@dataclass
class ChatMessage:
    """A single turn in the conversational chat history."""

    role: str  # "user" or "assistant"
    content: str
    citations: list[Citation] = field(default_factory=list)
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    )
    is_grounded: bool = True
    searched_docs: list[str] = field(default_factory=list)


@dataclass
class QuizQuestion:
    """A multiple-choice quiz question grounded in document content."""

    question: str
    options: list[str]
    correct_index: int
    explanation: str
    doc_name: str
    page_number: int


@dataclass
class GlossaryTerm:
    """An extracted term and its definition."""

    term: str
    definition: str
    doc_name: str
    page_number: int


@dataclass
class FAQItem:
    """A generated FAQ question-answer pair."""

    question: str
    answer: str
    doc_name: str
    page_number: int
    extra: dict[str, Any] = field(default_factory=dict)


class QueryType(str, Enum):
    """Classified user query intent for intelligent routing."""

    GENERAL = "general"
    EXACT_LOOKUP = "exact_lookup"
    NUMERICAL_COUNT = "numerical_count"
    SEMANTIC = "semantic"
    COMPARISON = "comparison"
    MULTI_SECTION = "multi_section"
    SUMMARY = "summary"


@dataclass
class SectionSummary:
    """Hierarchical summary for a logical section of a document."""

    section_id: str
    title: str
    start_page: int
    end_page: int
    summary: str
    key_facts: list[str] = field(default_factory=list)
    headings: list[str] = field(default_factory=list)


@dataclass
class StructuredStatement:
    """A numbered statement, problem, or list record extracted with page metadata."""

    statement_number: int
    title: str
    description: str
    category: str = ""
    organization: str = ""
    page_number: int = 1
    doc_name: str = ""
    raw_text: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class ExtractedStatistic:
    """A numerical statistic distinguishing explicitly stated vs calculated values."""

    label: str
    value: str
    page_number: int = 1
    is_calculated: bool = False
    context: str = ""


@dataclass
class ExtractedTable:
    """A structured table or columnar list extracted from a PDF page."""

    page_number: int
    headers: list[str] = field(default_factory=list)
    rows: list[list[str]] = field(default_factory=list)
    caption: str = ""


@dataclass
class DocumentMemory:
    """Complete per-document temporary memory built upon PDF upload."""

    doc_id: str
    doc_name: str
    analyzed_pages: int
    chunk_count: int
    master_summary: str
    section_summaries: list[SectionSummary] = field(default_factory=list)
    statements: list[StructuredStatement] = field(default_factory=list)
    statistics: list[ExtractedStatistic] = field(default_factory=list)
    organizations: list[str] = field(default_factory=list)
    important_dates: list[str] = field(default_factory=list)
    headings: list[str] = field(default_factory=list)
    important_facts: list[str] = field(default_factory=list)
    tables: list[ExtractedTable] = field(default_factory=list)
    lists: list[dict[str, Any]] = field(default_factory=list)
    validation_notes: list[str] = field(default_factory=list)
    uncertain_or_conflicting: list[str] = field(default_factory=list)
    summary_mode: str = "extractive"  # "llm" or "extractive"
    token_usage: dict[str, int] = field(default_factory=dict)
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    @property
    def extracted_record_count(self) -> int:
        return (
            len(self.statements)
            + len(self.statistics)
            + len(self.tables)
            + len(self.important_facts)
        )

