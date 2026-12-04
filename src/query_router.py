"""Intelligent query intent router for DocuMind AI."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.models import QueryType

_ORDINAL_RE = re.compile(r"\b(\d{1,4})\s*(?:st|nd|rd|th)\b", re.IGNORECASE)
_NAMED_NUM_RE = re.compile(
    r"\b(?:statement|problem|ps|item|entry|record|number|no\.?|#)\s*[-:#]?\s*(\d{1,4})\b",
    re.IGNORECASE,
)
_COMPARE_RE = re.compile(
    r"\b(?:compare|contrast|difference|differences|versus|vs\.?|between)\b",
    re.IGNORECASE,
)
_COUNT_RE = re.compile(
    r"\b(?:how\s+many|count|total\s+number|number\s+of|how\s+much)\b",
    re.IGNORECASE,
)
_SUMMARY_RE = re.compile(
    r"\b(?:summarize|summary|overview|key\s+findings|main\s+points|high[\s-]level|tl;dr)\b",
    re.IGNORECASE,
)
_GENERAL_DOC_RE = re.compile(
    r"\b(?:what\s+is\s+(?:this|the)\s+(?:document|pdf|file|report|paper)\s+about|"
    r"what\s+does\s+(?:this|the)\s+(?:document|pdf|file)\s+(?:cover|contain|discuss)|"
    r"tell\s+me\s+about\s+(?:this|the)\s+(?:document|pdf))\b",
    re.IGNORECASE,
)
_MULTI_SECTION_RE = re.compile(
    r"\b(?:throughout\s+(?:this|the)\s+(?:document|pdf)|across\s+(?:all|the)\s+(?:sections|pages|documents)|"
    r"major\s+(?:problems|themes|topics|findings|challenges)|all\s+the\s+(?:problems|topics|sections))\b",
    re.IGNORECASE,
)
_WHO_SUBMITTED_ORG_RE = re.compile(
    r"\b(?:which|what)\s+(?:organizations?|ministries|departments?|agencies|companies)\b",
    re.IGNORECASE,
)


@dataclass
class QueryPlan:
    """Routing decision and extracted parameters for a user query."""

    query_type: QueryType
    target_numbers: list[int] = field(default_factory=list)
    category_filter: str = ""
    asks_about_organizations: bool = False
    topic_keywords: list[str] = field(default_factory=list)


def extract_target_numbers(query: str) -> list[int]:
    """Extract statement/item numbers from ordinal or named references."""
    found: list[int] = []
    seen: set[int] = set()
    for regex in (_ORDINAL_RE, _NAMED_NUM_RE):
        for m in regex.finditer(query):
            num = int(m.group(1))
            if 1 <= num <= 1900 and num not in seen:
                seen.add(num)
                found.append(num)
    return found


def route_query(query: str) -> QueryPlan:
    """Classify user query intent and extract structured lookup parameters."""
    q = query.strip()
    target_numbers = extract_target_numbers(q)
    lower = q.lower()

    category = ""
    if re.search(r"\bhardware\b", lower):
        category = "Hardware"
    elif re.search(r"\bsoftware\b", lower):
        category = "Software"

    asks_orgs = bool(_WHO_SUBMITTED_ORG_RE.search(q))
    topic_keywords = [
        w
        for w in re.findall(r"[a-z]{4,}", lower)
        if w
        not in {
            "what",
            "which",
            "where",
            "when",
            "many",
            "there",
            "about",
            "from",
            "with",
            "that",
            "this",
            "these",
            "those",
            "explain",
            "summarize",
            "summary",
            "compare",
            "between",
            "statement",
            "statements",
            "problem",
            "problems",
            "document",
            "documents",
            "submitted",
        }
    ]

    # 1. Comparison with multiple targets or explicit comparison phrasing
    if _COMPARE_RE.search(q) or len(target_numbers) >= 2:
        return QueryPlan(
            query_type=QueryType.COMPARISON,
            target_numbers=target_numbers,
            category_filter=category,
            asks_about_organizations=asks_orgs,
            topic_keywords=topic_keywords,
        )

    # 2. Exact lookup (e.g. "What is the 40th statement?", "Who submitted statement 15?")
    if len(target_numbers) == 1:
        return QueryPlan(
            query_type=QueryType.EXACT_LOOKUP,
            target_numbers=target_numbers,
            category_filter=category,
            asks_about_organizations=asks_orgs,
            topic_keywords=topic_keywords,
        )

    # 3. Numerical / counting questions
    if _COUNT_RE.search(q):
        return QueryPlan(
            query_type=QueryType.NUMERICAL_COUNT,
            target_numbers=target_numbers,
            category_filter=category,
            asks_about_organizations=asks_orgs,
            topic_keywords=topic_keywords,
        )

    # 4. General document-about questions
    if _GENERAL_DOC_RE.search(q):
        return QueryPlan(
            query_type=QueryType.GENERAL,
            target_numbers=target_numbers,
            category_filter=category,
            asks_about_organizations=asks_orgs,
            topic_keywords=topic_keywords,
        )

    # 5. Multi-section questions
    if _MULTI_SECTION_RE.search(q):
        return QueryPlan(
            query_type=QueryType.MULTI_SECTION,
            target_numbers=target_numbers,
            category_filter=category,
            asks_about_organizations=asks_orgs,
            topic_keywords=topic_keywords,
        )

    # 6. Summary questions
    if _SUMMARY_RE.search(q):
        return QueryPlan(
            query_type=QueryType.SUMMARY,
            target_numbers=target_numbers,
            category_filter=category,
            asks_about_organizations=asks_orgs,
            topic_keywords=topic_keywords,
        )

    # 7. Default semantic / hybrid question
    return QueryPlan(
        query_type=QueryType.SEMANTIC,
        target_numbers=target_numbers,
        category_filter=category,
        asks_about_organizations=asks_orgs,
        topic_keywords=topic_keywords,
    )
