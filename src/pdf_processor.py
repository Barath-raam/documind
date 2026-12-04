"""PDF validation, text extraction, and page-preserving chunking using PyMuPDF."""

from __future__ import annotations

import hashlib
import re
from typing import Callable

import pymupdf  # PyMuPDF

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:  # pragma: no cover - fallback if splitter package missing
    RecursiveCharacterTextSplitter = None  # type: ignore[assignment]

from src.models import DocumentChunk, DocumentInfo, DocumentStatus, PageText

SCANNED_MIN_TOTAL_CHARS = 40


def compute_doc_id(file_bytes: bytes) -> str:
    """Compute a deterministic 16-character content hash for deduplication."""
    return hashlib.sha256(file_bytes).hexdigest()[:16]


def validate_pdf_bytes(
    file_name: str,
    file_bytes: bytes,
    max_file_size_bytes: int,
) -> tuple[bool, str]:
    """Validate PDF filename, size, and magic header bytes."""
    if not file_name.lower().endswith(".pdf"):
        return False, f"'{file_name}' is not a PDF file (.pdf extension required)."
    if not file_bytes or len(file_bytes) == 0:
        return False, f"'{file_name}' is empty (0 bytes)."
    if len(file_bytes) > max_file_size_bytes:
        max_mb = max_file_size_bytes / (1024 * 1024)
        actual_mb = len(file_bytes) / (1024 * 1024)
        return (
            False,
            f"'{file_name}' ({actual_mb:.1f} MB) exceeds the {max_mb:.0f} MB size limit.",
        )
    if b"%PDF-" not in file_bytes[:1024]:
        return False, f"'{file_name}' does not have a valid PDF header."
    return True, ""


def _clean_page_text(raw_text: str) -> str:
    """Normalize excessive whitespace while preserving paragraph structure."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse runs of spaces/tabs on a line
    text = re.sub(r"[ \t]+", " ", text)
    # Collapse 3+ newlines into double newline
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _fallback_split_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Simple recursive-style character splitter fallback."""
    if len(text) <= chunk_size:
        return [text] if text.strip() else []
    chunks: list[str] = []
    start = 0
    step = max(1, chunk_size - chunk_overlap)
    while start < len(text):
        end = min(len(text), start + chunk_size)
        if end < len(text):
            # Try to break at paragraph, newline, or space
            for sep in ("\n\n", "\n", ". ", " "):
                pos = text.rfind(sep, start + chunk_size // 2, end)
                if pos != -1:
                    end = pos + len(sep)
                    break
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(start + 1, end - chunk_overlap)
    return chunks


def split_text_into_chunks(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[str]:
    """Split text into overlapping semantic chunks."""
    if not text.strip():
        return []
    if RecursiveCharacterTextSplitter is not None:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", "? ", "! ", " ", ""],
            length_function=len,
        )
        return [c.strip() for c in splitter.split_text(text) if c.strip()]
    return _fallback_split_text(text, chunk_size, chunk_overlap)


def process_pdf(
    file_name: str,
    file_bytes: bytes,
    max_file_size_bytes: int = 50 * 1024 * 1024,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    progress_callback: Callable[[float, str], None] | None = None,
) -> tuple[DocumentInfo, list[DocumentChunk]]:
    """
    Validate, extract text page-by-page, detect scanned/empty/corrupted PDFs,
    and chunk text while preserving document name and 1-indexed page metadata.
    """
    doc_id = compute_doc_id(file_bytes)
    file_size = len(file_bytes)

    is_valid, err_msg = validate_pdf_bytes(file_name, file_bytes, max_file_size_bytes)
    if not is_valid:
        return (
            DocumentInfo(
                doc_id=doc_id,
                file_name=file_name,
                file_size_bytes=file_size,
                page_count=0,
                chunk_count=0,
                status=DocumentStatus.CORRUPTED,
                status_message=err_msg,
            ),
            [],
        )

    if progress_callback:
        progress_callback(0.1, f"Opening {file_name}...")

    try:
        pdf_doc = pymupdf.open(stream=file_bytes, filetype="pdf")
    except Exception as exc:
        return (
            DocumentInfo(
                doc_id=doc_id,
                file_name=file_name,
                file_size_bytes=file_size,
                page_count=0,
                chunk_count=0,
                status=DocumentStatus.CORRUPTED,
                status_message=f"Could not open PDF (file may be corrupted): {exc}",
            ),
            [],
        )

    try:
        if pdf_doc.needs_pass:
            return (
                DocumentInfo(
                    doc_id=doc_id,
                    file_name=file_name,
                    file_size_bytes=file_size,
                    page_count=pdf_doc.page_count,
                    chunk_count=0,
                    status=DocumentStatus.CORRUPTED,
                    status_message="PDF is password-protected/encrypted and cannot be read.",
                ),
                [],
            )

        page_count = pdf_doc.page_count
        if page_count == 0:
            return (
                DocumentInfo(
                    doc_id=doc_id,
                    file_name=file_name,
                    file_size_bytes=file_size,
                    page_count=0,
                    chunk_count=0,
                    status=DocumentStatus.EMPTY,
                    status_message="PDF contains 0 pages.",
                ),
                [],
            )

        pages: list[PageText] = []
        total_chars = 0
        has_images = False

        for idx in range(page_count):
            page = pdf_doc.load_page(idx)
            raw_text = page.get_text("text") or ""
            cleaned = _clean_page_text(raw_text)
            char_len = len(cleaned)
            total_chars += char_len
            if not has_images and len(page.get_images(full=False)) > 0:
                has_images = True
            pages.append(
                PageText(
                    page_number=idx + 1,
                    text=cleaned,
                    char_count=char_len,
                )
            )
            if progress_callback and (idx % max(1, page_count // 5) == 0 or idx == page_count - 1):
                pct = 0.1 + 0.5 * ((idx + 1) / page_count)
                progress_callback(pct, f"Extracting page {idx + 1}/{page_count} of {file_name}...")
    finally:
        pdf_doc.close()

    if total_chars == 0 and not has_images:
        return (
            DocumentInfo(
                doc_id=doc_id,
                file_name=file_name,
                file_size_bytes=file_size,
                page_count=page_count,
                chunk_count=0,
                status=DocumentStatus.EMPTY,
                status_message="PDF contains no extractable text or images.",
                pages=pages,
            ),
            [],
        )

    if total_chars < SCANNED_MIN_TOTAL_CHARS:
        return (
            DocumentInfo(
                doc_id=doc_id,
                file_name=file_name,
                file_size_bytes=file_size,
                page_count=page_count,
                chunk_count=0,
                status=DocumentStatus.SCANNED,
                status_message=(
                    "No selectable text detected — this appears to be a scanned or image-only PDF. "
                    "Please upload a text-searchable PDF or run OCR first."
                ),
                pages=pages,
            ),
            [],
        )

    if progress_callback:
        progress_callback(0.7, f"Chunking {file_name}...")

    chunks: list[DocumentChunk] = []
    global_chunk_idx = 0
    for page in pages:
        if not page.text:
            continue
        page_chunks = split_text_into_chunks(
            page.text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        for piece in page_chunks:
            chunk_id = f"{doc_id}_p{page.page_number}_c{global_chunk_idx}"
            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    doc_name=file_name,
                    page_number=page.page_number,
                    chunk_index=global_chunk_idx,
                    text=piece,
                    char_count=len(piece),
                )
            )
            global_chunk_idx += 1

    if not chunks:
        return (
            DocumentInfo(
                doc_id=doc_id,
                file_name=file_name,
                file_size_bytes=file_size,
                page_count=page_count,
                chunk_count=0,
                status=DocumentStatus.EMPTY,
                status_message="No usable text chunks could be created from this PDF.",
                pages=pages,
            ),
            [],
        )

    if progress_callback:
        progress_callback(0.85, f"Extracted {len(chunks)} chunks from {file_name}.")

    return (
        DocumentInfo(
            doc_id=doc_id,
            file_name=file_name,
            file_size_bytes=file_size,
            page_count=page_count,
            chunk_count=len(chunks),
            status=DocumentStatus.READY,
            status_message=f"Processed {page_count} pages into {len(chunks)} chunks.",
            pages=pages,
        ),
        chunks,
    )
