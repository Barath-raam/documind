"""Utilities to export DocuMind AI chat conversations in Markdown, JSON, and TXT formats."""

from __future__ import annotations

import json
from datetime import datetime, timezone

from src.models import ChatMessage


def export_chat_markdown(messages: list[ChatMessage]) -> str:
    """Format chat conversation with citations as a clean Markdown document."""
    exported_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines = [
        "# DocuMind AI — Conversation Export",
        f"_Exported at: {exported_at}_",
        "",
        "---",
        "",
    ]
    for msg in messages:
        speaker = "User" if msg.role == "user" else "DocuMind AI"
        lines.append(f"### {speaker} ({msg.timestamp})")
        lines.append("")
        lines.append(msg.content)
        if msg.citations:
            lines.append("")
            lines.append("**Sources:**")
            for cit in msg.citations:
                lines.append(
                    f"- **[{cit.citation_id}] {cit.doc_name}** — Page {cit.page_number} "
                    f"(Relevance: {cit.score:.0%})"
                )
                lines.append(f"  > {cit.excerpt}")
        lines.extend(["", "---", ""])
    return "\n".join(lines)


def export_chat_json(messages: list[ChatMessage]) -> str:
    """Serialize chat conversation and verified citations to JSON."""
    payload = {
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "message_count": len(messages),
        "messages": [
            {
                "role": m.role,
                "content": m.content,
                "timestamp": m.timestamp,
                "is_grounded": m.is_grounded,
                "searched_docs": m.searched_docs,
                "citations": [
                    {
                        "citation_id": c.citation_id,
                        "doc_name": c.doc_name,
                        "page_number": c.page_number,
                        "score": round(c.score, 4),
                        "excerpt": c.excerpt,
                        "full_text": c.full_text,
                    }
                    for c in m.citations
                ],
            }
            for m in messages
        ],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def export_chat_text(messages: list[ChatMessage]) -> str:
    """Format chat conversation as plain text."""
    lines = ["DocuMind AI — Conversation Export", "=" * 40, ""]
    for msg in messages:
        speaker = "USER" if msg.role == "user" else "DOCUMIND AI"
        lines.append(f"[{msg.timestamp}] {speaker}:")
        lines.append(msg.content)
        if msg.citations:
            lines.append("Sources:")
            for cit in msg.citations:
                lines.append(
                    f"  [{cit.citation_id}] {cit.doc_name} (Page {cit.page_number}, "
                    f"Score {cit.score:.0%}): {cit.excerpt}"
                )
        lines.append("-" * 40)
    return "\n".join(lines)
