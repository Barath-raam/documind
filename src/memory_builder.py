"""Temporary Document Memory builder, hierarchical summarizer, and structured fact extractor."""

from __future__ import annotations

import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable

from src.llm_client import LLMClient
from src.models import (
    DocumentChunk,
    DocumentInfo,
    DocumentMemory,
    ExtractedStatistic,
    ExtractedTable,
    PageText,
    SectionSummary,
    StructuredStatement,
)

# Regex patterns for deterministic structured extraction
_STATEMENT_START_RE = re.compile(
    r"^(?:Statement\s*(?:No\.?|Number|#)?\s*|PS[-\s]*|Problem\s*(?:Statement)?\s*#?\s*)?(\d{1,4})\s*[:.)\-]\s+(.+)$",
    re.IGNORECASE,
)
_CATEGORY_LINE_RE = re.compile(
    r"(?:Category|Theme|Domain|Type)\s*[:\-]\s*([A-Za-z0-9 &/\-]+)",
    re.IGNORECASE,
)
_ORG_LINE_RE = re.compile(
    r"(?:Organization|Submitted\s+by|Agency|Ministry|Department|Company)\s*[:\-]\s*([^\n|;]+)",
    re.IGNORECASE,
)
_DATE_RE = re.compile(
    r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|"
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\s+\d{1,2},?\s+\d{4}|Q[1-4]\s+\d{4})\b"
)
_STAT_RE = re.compile(
    r"([A-Za-z][A-Za-z0-9\s\-/]{2,40}?\s*(?::|is|are|was|were|reached|totaled|of)\s*)"
    r"(\$?\d[\d,]*(?:\.\d+)?\s*(?:%|percent|million|billion|thousand|crore|lakh|units|days|hours|GW|MW|km)?)",
    re.IGNORECASE,
)
_ORG_ENTITY_RE = re.compile(
    r"\b((?:Ministry|Department|Council|Authority|Board|Institute|University|Corporation|Agency)\s+of\s+[A-Z][A-Za-z&,\s]{2,45}|"
    r"[A-Z][A-Za-z0-9&\s]{2,35}\s+(?:Corporation|Corp\.?|Ltd\.?|Inc\.?|Technologies|Systems|Labs|Institute|Authority|Ministry|Department))\b"
)


def _extract_headings(pages: list[PageText]) -> list[str]:
    headings: list[str] = []
    seen: set[str] = set()
    for page in pages:
        for line in page.text.splitlines():
            s = line.strip()
            if not s or len(s) > 95 or len(s) < 4:
                continue
            is_numbered_heading = bool(re.match(r"^(?:Section|Chapter|Part)\s+\d+", s, re.IGNORECASE))
            is_all_caps = s.isupper() and any(c.isalpha() for c in s) and len(s.split()) <= 10
            is_colon_header = s.endswith(":") and len(s.split()) <= 8 and not s.lower().startswith(("http", "note"))
            if (is_numbered_heading or is_all_caps or is_colon_header) and s not in seen:
                seen.add(s)
                headings.append(s.rstrip(":"))
    return headings[:40]


def _extract_tables_and_lists(pages: list[PageText]) -> tuple[list[ExtractedTable], list[dict[str, Any]]]:
    tables: list[ExtractedTable] = []
    lists: list[dict[str, Any]] = []

    for page in pages:
        lines = [ln.strip() for ln in page.text.splitlines() if ln.strip()]
        # Detect pipe-delimited tables
        table_block: list[list[str]] = []
        for ln in lines:
            if "|" in ln and ln.count("|") >= 2:
                cells = [c.strip() for c in ln.strip("|").split("|")]
                if all(set(c) <= {"-", ":", " "} for c in cells):
                    continue
                table_block.append(cells)
            else:
                if len(table_block) >= 2:
                    tables.append(
                        ExtractedTable(
                            page_number=page.page_number,
                            headers=table_block[0],
                            rows=table_block[1:],
                        )
                    )
                table_block = []
        if len(table_block) >= 2:
            tables.append(
                ExtractedTable(
                    page_number=page.page_number,
                    headers=table_block[0],
                    rows=table_block[1:],
                )
            )

        # Detect bulleted lists
        bullet_items: list[str] = []
        for ln in lines:
            if re.match(r"^(?:[-*•])\s+(.+)$", ln):
                bullet_items.append(re.sub(r"^(?:[-*•])\s+", "", ln).strip())
            else:
                if len(bullet_items) >= 2:
                    lists.append({"page_number": page.page_number, "items": bullet_items[:20]})
                bullet_items = []
        if len(bullet_items) >= 2:
            lists.append({"page_number": page.page_number, "items": bullet_items[:20]})

    return tables, lists


def _infer_category(text: str) -> str:
    m = _CATEGORY_LINE_RE.search(text)
    if m:
        return m.group(1).strip().rstrip(".")
    lower = text.lower()
    has_hw = bool(re.search(r"\bhardware\b", lower))
    has_sw = bool(re.search(r"\bsoftware\b", lower))
    if has_hw and not has_sw:
        return "Hardware"
    if has_sw and not has_hw:
        return "Software"
    return ""


def _infer_organization(text: str) -> str:
    m = _ORG_LINE_RE.search(text)
    if m:
        return m.group(1).strip().rstrip(".")
    m2 = _ORG_ENTITY_RE.search(text)
    if m2:
        return m2.group(1).strip()
    return ""


def _extract_numbered_statements(
    doc_name: str,
    pages: list[PageText],
) -> tuple[list[StructuredStatement], list[str], list[str]]:
    """
    Deterministically extract numbered statements/records while preserving original numbering,
    category, organization, description, and page numbers.
    """
    statements: list[StructuredStatement] = []
    current: dict[str, Any] | None = None

    def _flush() -> None:
        nonlocal current
        if current is None:
            return
        raw = "\n".join(current["lines"]).strip()
        title = current["title"].strip()
        desc = "\n".join(current["desc_lines"]).strip() or title
        cat = _infer_category(raw)
        org = _infer_organization(raw)
        statements.append(
            StructuredStatement(
                statement_number=current["num"],
                title=title,
                description=desc,
                category=cat,
                organization=org,
                page_number=current["page_number"],
                doc_name=doc_name,
                raw_text=raw,
            )
        )
        current = None

    for page in pages:
        for line in page.text.splitlines():
            stripped = line.strip()
            if not stripped:
                continue

            # Pipe table row starting with a statement number: | 12 | Title | Category | Org |
            pipe_match = re.match(r"^\|?\s*(\d{1,4})\s*\|\s*(.+)$", stripped)
            if pipe_match and "|" in pipe_match.group(2):
                _flush()
                num = int(pipe_match.group(1))
                cols = [c.strip() for c in pipe_match.group(2).strip("|").split("|")]
                title = cols[0] if cols else ""
                cat = ""
                org = ""
                desc_parts = []
                for col in cols[1:]:
                    if not cat and col.lower() in ("hardware", "software"):
                        cat = col.title()
                    elif not org and len(col) > 2:
                        org = col
                    else:
                        desc_parts.append(col)
                statements.append(
                    StructuredStatement(
                        statement_number=num,
                        title=title,
                        description=" — ".join(desc_parts) if desc_parts else title,
                        category=cat,
                        organization=org,
                        page_number=page.page_number,
                        doc_name=doc_name,
                        raw_text=stripped,
                    )
                )
                continue

            m = _STATEMENT_START_RE.match(stripped)
            if m:
                num = int(m.group(1))
                rest = m.group(2).strip()
                # Avoid treating years like "2025: ..." as statement numbers
                if num > 1900 and num < 2100:
                    if current is not None:
                        current["lines"].append(stripped)
                        current["desc_lines"].append(stripped)
                    continue
                _flush()
                current = {
                    "num": num,
                    "title": rest,
                    "page_number": page.page_number,
                    "lines": [stripped],
                    "desc_lines": [],
                }
            elif current is not None:
                current["lines"].append(stripped)
                current["desc_lines"].append(stripped)

    _flush()

    # Validation & conflict detection
    validation_notes: list[str] = []
    conflicts: list[str] = []
    if statements:
        nums = [s.statement_number for s in statements]
        counts = Counter(nums)
        dups = [n for n, c in counts.items() if c > 1]
        if dups:
            conflicts.append(
                f"Duplicate statement numbers detected: {sorted(dups)}."
            )
        max_num = max(nums)
        min_num = min(nums)
        if min_num == 1 and max_num <= 500:
            missing = sorted(set(range(1, max_num + 1)) - set(nums))
            if missing and len(missing) <= 10:
                validation_notes.append(
                    f"Extracted {len(statements)} statements (1..{max_num}); missing numbers: {missing}."
                )
            elif not missing:
                validation_notes.append(
                    f"Validated contiguous numbering for all {len(statements)} statements (1..{max_num})."
                )
        else:
            validation_notes.append(f"Extracted {len(statements)} numbered statements.")

    return statements, validation_notes, conflicts


def _extract_entities_and_stats(
    pages: list[PageText],
    statements: list[StructuredStatement],
) -> tuple[list[ExtractedStatistic], list[str], list[str]]:
    stats: list[ExtractedStatistic] = []
    orgs: list[str] = []
    dates: list[str] = []
    seen_orgs: set[str] = set()
    seen_dates: set[str] = set()

    for s in statements:
        if s.organization and s.organization not in seen_orgs:
            seen_orgs.add(s.organization)
            orgs.append(s.organization)

    for page in pages:
        for m in _ORG_ENTITY_RE.finditer(page.text):
            org = " ".join(m.group(1).split())
            if org not in seen_orgs and len(org) >= 4:
                seen_orgs.add(org)
                orgs.append(org)

        for m in _DATE_RE.finditer(page.text):
            dt = m.group(0).strip()
            if dt not in seen_dates:
                seen_dates.add(dt)
                dates.append(dt)

        for m in _STAT_RE.finditer(page.text):
            label = " ".join(m.group(1).split()).rstrip(": ")
            val = " ".join(m.group(2).split())
            if len(stats) < 40:
                stats.append(
                    ExtractedStatistic(
                        label=label,
                        value=val,
                        page_number=page.page_number,
                        is_calculated=False,
                        context=m.group(0).strip(),
                    )
                )

    # Add calculated counts from validated statements
    if statements:
        stats.insert(
            0,
            ExtractedStatistic(
                label="Total extracted numbered statements",
                value=str(len(statements)),
                page_number=1,
                is_calculated=True,
                context=f"Counted across {len({s.page_number for s in statements})} pages",
            ),
        )
        cat_counts = Counter(s.category for s in statements if s.category)
        for cat, cnt in cat_counts.items():
            stats.insert(
                1,
                ExtractedStatistic(
                    label=f"Calculated {cat} statement count",
                    value=str(cnt),
                    page_number=1,
                    is_calculated=True,
                    context=f"Counted from extracted statements with category '{cat}'",
                ),
            )
        if orgs:
            stats.append(
                ExtractedStatistic(
                    label="Calculated unique organizations",
                    value=str(len(orgs)),
                    page_number=1,
                    is_calculated=True,
                    context="Unique organizations extracted from document",
                )
            )

    return stats, orgs[:80], dates[:40]


def _group_pages_into_sections(pages: list[PageText], pages_per_section: int = 4) -> list[list[PageText]]:
    non_empty = [p for p in pages if p.text.strip()]
    if not non_empty:
        return []
    return [
        non_empty[i : i + pages_per_section]
        for i in range(0, len(non_empty), pages_per_section)
    ]


def _extractive_section_summary(
    section_pages: list[PageText],
    section_idx: int,
) -> SectionSummary:
    start_p = section_pages[0].page_number
    end_p = section_pages[-1].page_number
    combined = "\n".join(p.text for p in section_pages)
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", combined) if len(s.strip()) > 25]
    top_sentences = sentences[:5]
    summary = " ".join(top_sentences)
    if len(summary) > 700:
        summary = summary[:700].rsplit(" ", 1)[0] + "..."
    headings = _extract_headings(section_pages)
    title = headings[0] if headings else f"Pages {start_p}–{end_p}"
    return SectionSummary(
        section_id=f"sec_{section_idx}",
        title=title,
        start_page=start_p,
        end_page=end_p,
        summary=summary or f"Content from pages {start_p} to {end_p}.",
        key_facts=top_sentences[:4],
        headings=headings,
    )


def _call_llm_with_retry(
    llm_client: LLMClient,
    system_prompt: str,
    user_prompt: str,
    max_retries: int = 2,
) -> str:
    delay = 1.5
    for attempt in range(max_retries + 1):
        try:
            return llm_client.generate(system_prompt, user_prompt, temperature=0.1)
        except Exception as exc:
            msg = str(exc).lower()
            if attempt < max_retries and ("429" in msg or "rate" in msg or "quota" in msg):
                time.sleep(delay)
                delay *= 2
                continue
            raise


def build_document_memory(
    doc_info: DocumentInfo,
    chunks: list[DocumentChunk],
    llm_client: LLMClient | None = None,
    progress_callback: Callable[[float, str], None] | None = None,
) -> DocumentMemory:
    """
    Build hierarchical temporary memory and structured facts for an uploaded PDF.
    Uses deterministic extraction for exact numbering/counts/tables and LLM
    hierarchical summarization when credentials are available.
    """
    pages = doc_info.pages
    headings = _extract_headings(pages)
    tables, lists = _extract_tables_and_lists(pages)
    statements, validation_notes, conflicts = _extract_numbered_statements(
        doc_info.file_name, pages
    )
    statistics, organizations, dates = _extract_entities_and_stats(pages, statements)

    sections = _group_pages_into_sections(pages, pages_per_section=4)
    section_summaries: list[SectionSummary] = []
    important_facts: list[str] = []
    summary_mode = "extractive"
    token_usage = {"llm_calls": 0}

    use_llm = llm_client is not None and llm_client.is_configured and len(sections) > 0

    if use_llm and llm_client is not None:
        try:
            for idx, sec_pages in enumerate(sections):
                if progress_callback:
                    progress_callback(
                        0.1 + 0.7 * ((idx + 1) / len(sections)),
                        f"Summarizing section {idx + 1}/{len(sections)} of {doc_info.file_name}...",
                    )
                start_p = sec_pages[0].page_number
                end_p = sec_pages[-1].page_number
                sec_text = "\n\n".join(
                    f"[Page {p.page_number}]\n{p.text[:3500]}" for p in sec_pages
                )
                sys_prompt = (
                    "Summarize this document section accurately, preserving original terminology, "
                    "numbers, organizations, and page references. Return JSON: "
                    '{"title": "...", "summary": "...", "key_facts": ["fact (p. X)"]}.'
                )
                raw = _call_llm_with_retry(
                    llm_client,
                    sys_prompt,
                    f"Pages {start_p}-{end_p}:\n\n{sec_text}",
                )
                token_usage["llm_calls"] += 1
                cleaned = raw.strip()
                fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned)
                if fence:
                    cleaned = fence.group(1).strip()
                parsed = json.loads(cleaned)
                facts = [str(f).strip() for f in parsed.get("key_facts", []) if str(f).strip()]
                important_facts.extend(facts)
                section_summaries.append(
                    SectionSummary(
                        section_id=f"sec_{idx + 1}",
                        title=str(parsed.get("title") or f"Pages {start_p}-{end_p}"),
                        start_page=start_p,
                        end_page=end_p,
                        summary=str(parsed.get("summary", "")).strip(),
                        key_facts=facts,
                        headings=_extract_headings(sec_pages),
                    )
                )

            if progress_callback:
                progress_callback(0.9, f"Synthesizing master summary for {doc_info.file_name}...")
            sec_digest = "\n\n".join(
                f"Section {s.title} (pp. {s.start_page}-{s.end_page}): {s.summary}"
                for s in section_summaries
            )
            master_summary = _call_llm_with_retry(
                llm_client,
                "Create a detailed, well-structured master summary of the entire document from these section summaries. Preserve original terminology, counts, and page ranges.",
                sec_digest[:14000],
            )
            token_usage["llm_calls"] += 1
            summary_mode = "llm"
        except Exception:
            # Graceful fallback to extractive hierarchical summary if rate-limited or offline
            section_summaries = [
                _extractive_section_summary(sec, idx + 1) for idx, sec in enumerate(sections)
            ]
            important_facts = [f for s in section_summaries for f in s.key_facts][:25]
            master_summary = " ".join(s.summary for s in section_summaries[:4])
            summary_mode = "extractive"
    else:
        section_summaries = [
            _extractive_section_summary(sec, idx + 1) for idx, sec in enumerate(sections)
        ]
        important_facts = [f for s in section_summaries for f in s.key_facts][:25]
        overview_parts = [f"- **{s.title} (pp. {s.start_page}-{s.end_page})**: {s.summary}" for s in section_summaries[:6]]
        master_summary = "\n".join(overview_parts) if overview_parts else doc_info.status_message

    return DocumentMemory(
        doc_id=doc_info.doc_id,
        doc_name=doc_info.file_name,
        analyzed_pages=doc_info.page_count,
        chunk_count=len(chunks),
        master_summary=master_summary,
        section_summaries=section_summaries,
        statements=statements,
        statistics=statistics,
        organizations=organizations,
        important_dates=dates,
        headings=headings,
        important_facts=important_facts[:40],
        tables=tables,
        lists=lists,
        validation_notes=validation_notes,
        uncertain_or_conflicting=conflicts,
        summary_mode=summary_mode,
        token_usage=token_usage,
    )


class DocumentMemoryStore:
    """Manages isolated per-document temporary memories with persistence."""

    def __init__(self) -> None:
        self._memories: dict[str, DocumentMemory] = {}

    @property
    def memories(self) -> dict[str, DocumentMemory]:
        return self._memories

    def has_memory(self, doc_id: str) -> bool:
        return doc_id in self._memories

    def get_memory(self, doc_id: str) -> DocumentMemory | None:
        return self._memories.get(doc_id)

    def get_memories(self, doc_ids_filter: list[str] | None = None) -> list[DocumentMemory]:
        if doc_ids_filter is None:
            return list(self._memories.values())
        allowed = set(doc_ids_filter)
        return [m for d_id, m in self._memories.items() if d_id in allowed]

    def add_memory(self, memory: DocumentMemory) -> None:
        self._memories[memory.doc_id] = memory

    def remove_memory(self, doc_id: str) -> bool:
        if doc_id in self._memories:
            del self._memories[doc_id]
            return True
        return False

    def clear(self) -> None:
        self._memories.clear()

    def save(self, directory: Path) -> None:
        mem_dir = directory / "memories"
        mem_dir.mkdir(parents=True, exist_ok=True)
        # Remove stale memory files for deleted documents
        existing_files = set(mem_dir.glob("*.json"))
        active_files = {mem_dir / f"{d_id}.json" for d_id in self._memories}
        for stale in existing_files - active_files:
            stale.unlink(missing_ok=True)

        for doc_id, m in self._memories.items():
            payload = {
                "doc_id": m.doc_id,
                "doc_name": m.doc_name,
                "analyzed_pages": m.analyzed_pages,
                "chunk_count": m.chunk_count,
                "master_summary": m.master_summary,
                "section_summaries": [
                    {
                        "section_id": s.section_id,
                        "title": s.title,
                        "start_page": s.start_page,
                        "end_page": s.end_page,
                        "summary": s.summary,
                        "key_facts": s.key_facts,
                        "headings": s.headings,
                    }
                    for s in m.section_summaries
                ],
                "statements": [
                    {
                        "statement_number": st.statement_number,
                        "title": st.title,
                        "description": st.description,
                        "category": st.category,
                        "organization": st.organization,
                        "page_number": st.page_number,
                        "doc_name": st.doc_name,
                        "raw_text": st.raw_text,
                        "extra": st.extra,
                    }
                    for st in m.statements
                ],
                "statistics": [
                    {
                        "label": st.label,
                        "value": st.value,
                        "page_number": st.page_number,
                        "is_calculated": st.is_calculated,
                        "context": st.context,
                    }
                    for st in m.statistics
                ],
                "organizations": m.organizations,
                "important_dates": m.important_dates,
                "headings": m.headings,
                "important_facts": m.important_facts,
                "tables": [
                    {
                        "page_number": t.page_number,
                        "headers": t.headers,
                        "rows": t.rows,
                        "caption": t.caption,
                    }
                    for t in m.tables
                ],
                "lists": m.lists,
                "validation_notes": m.validation_notes,
                "uncertain_or_conflicting": m.uncertain_or_conflicting,
                "summary_mode": m.summary_mode,
                "token_usage": m.token_usage,
                "created_at": m.created_at,
            }
            (mem_dir / f"{doc_id}.json").write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

    @classmethod
    def load(cls, directory: Path) -> DocumentMemoryStore:
        store = cls()
        mem_dir = directory / "memories"
        if not mem_dir.exists():
            return store
        for path in mem_dir.glob("*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                mem = DocumentMemory(
                    doc_id=data["doc_id"],
                    doc_name=data["doc_name"],
                    analyzed_pages=int(data.get("analyzed_pages", 0)),
                    chunk_count=int(data.get("chunk_count", 0)),
                    master_summary=data.get("master_summary", ""),
                    section_summaries=[
                        SectionSummary(**s) for s in data.get("section_summaries", [])
                    ],
                    statements=[
                        StructuredStatement(**st) for st in data.get("statements", [])
                    ],
                    statistics=[
                        ExtractedStatistic(**st) for st in data.get("statistics", [])
                    ],
                    organizations=data.get("organizations", []),
                    important_dates=data.get("important_dates", []),
                    headings=data.get("headings", []),
                    important_facts=data.get("important_facts", []),
                    tables=[ExtractedTable(**t) for t in data.get("tables", [])],
                    lists=data.get("lists", []),
                    validation_notes=data.get("validation_notes", []),
                    uncertain_or_conflicting=data.get("uncertain_or_conflicting", []),
                    summary_mode=data.get("summary_mode", "extractive"),
                    token_usage=data.get("token_usage", {}),
                    created_at=data.get("created_at", ""),
                )
                store.add_memory(mem)
            except Exception:
                continue
        return store
