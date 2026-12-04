"""Tests for PDF validation, extraction, error handling, and chunking."""

from __future__ import annotations

import pymupdf

from src.models import DocumentStatus
from src.pdf_processor import compute_doc_id, process_pdf


def _make_pdf_bytes(pages: list[str]) -> bytes:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def test_process_valid_multipage_pdf() -> None:
    pdf_bytes = _make_pdf_bytes(
        [
            "Page one discusses quarterly revenue growth of 18 percent in North America.",
            "Page two covers cloud infrastructure migration and Kubernetes autoscaling.",
        ]
    )
    info, chunks = process_pdf("annual_report.pdf", pdf_bytes, chunk_size=200, chunk_overlap=30)

    assert info.status == DocumentStatus.READY
    assert info.page_count == 2
    assert info.chunk_count == len(chunks)
    assert len(chunks) >= 2
    assert chunks[0].doc_name == "annual_report.pdf"
    assert chunks[0].page_number == 1
    assert chunks[-1].page_number == 2
    assert info.doc_id == compute_doc_id(pdf_bytes)


def test_process_corrupted_pdf() -> None:
    info, chunks = process_pdf("broken.pdf", b"not a real pdf at all")
    assert info.status == DocumentStatus.CORRUPTED
    assert chunks == []


def test_process_empty_text_pdf() -> None:
    pdf_bytes = _make_pdf_bytes(["", ""])
    info, chunks = process_pdf("blank.pdf", pdf_bytes)
    assert info.status == DocumentStatus.EMPTY
    assert chunks == []


def test_process_invalid_extension_and_oversized() -> None:
    info_ext, _ = process_pdf("notes.txt", b"%PDF-1.4 fake")
    assert info_ext.status == DocumentStatus.CORRUPTED

    pdf_bytes = _make_pdf_bytes(["Hello world " * 20])
    info_big, _ = process_pdf("huge.pdf", pdf_bytes, max_file_size_bytes=50)
    assert info_big.status == DocumentStatus.CORRUPTED
    assert "size limit" in info_big.status_message.lower()
