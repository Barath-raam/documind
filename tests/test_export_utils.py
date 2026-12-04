"""Tests for chat export utilities."""

from __future__ import annotations

import json

from src.export_utils import export_chat_json, export_chat_markdown, export_chat_text
from src.models import ChatMessage, Citation


def test_export_formats_include_messages_and_citations() -> None:
    messages = [
        ChatMessage(role="user", content="What is the SLA uptime?"),
        ChatMessage(
            role="assistant",
            content="The guaranteed uptime is 99.9% [1].",
            citations=[
                Citation(
                    citation_id=1,
                    doc_name="sla.pdf",
                    page_number=4,
                    excerpt="Guaranteed monthly uptime is 99.9%.",
                    full_text="Guaranteed monthly uptime is 99.9% for production tiers.",
                    score=0.88,
                )
            ],
        ),
    ]

    md = export_chat_markdown(messages)
    assert "DocuMind AI" in md
    assert "sla.pdf" in md
    assert "Page 4" in md

    txt = export_chat_text(messages)
    assert "99.9%" in txt
    assert "sla.pdf" in txt

    parsed = json.loads(export_chat_json(messages))
    assert parsed["message_count"] == 2
    assert parsed["messages"][1]["citations"][0]["page_number"] == 4
