# DocuMind AI — AI-Powered Document Intelligence Assistant

DocuMind AI is a production-quality Retrieval-Augmented Generation (RAG) web application built with **Streamlit**, **PyMuPDF**, **FAISS**, and **OpenAI / Google Gemini** APIs. Upload one or multiple PDF documents, ask natural-language questions, and receive grounded answers with verified page-level citations.

## Features

- **PDF Upload & Validation**: Multi-file upload, size/type/magic-byte validation, SHA-256 deduplication (skips reprocessing unchanged PDFs), progress tracking, and graceful handling of corrupted, encrypted, scanned, and empty PDFs.
- **Intelligent Processing & FAISS Vector Store**: Page-by-page extraction via PyMuPDF, semantic chunking via LangChain text splitters, L2-normalized embeddings, and persistent FAISS indexing with document-level removal and filtering.
- **Conversational RAG with Strict Citations**: History-aware query contextualization, multi-document balanced retrieval, inline `[1]` citations, expandable full-chunk source inspection, and strict refusal (`"I couldn't find sufficient information about this in your uploaded documents."`) when evidence is missing.
- **Document Intelligence Suite**: Executive summaries, key points, glossary/term extraction, FAQs, interactive multiple-choice quizzes, and chat export (Markdown, JSON, TXT).

## Quick Start

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure credentials**:
   Copy `.env.example` to `.env` and add your `OPENAI_API_KEY` or `GEMINI_API_KEY` (or configure them directly in the app sidebar).

3. **Run the application**:
   ```bash
   streamlit run app.py
   ```

4. **Run tests**:
   ```bash
   pytest -v
   ```
