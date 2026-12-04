"""DocuMind AI — Production AI-Powered Document Intelligence Assistant."""

from __future__ import annotations

import html
from pathlib import Path

import streamlit as st

from src.config import AppConfig, get_config
from src.document_intelligence import (
    extract_glossary,
    extract_key_points,
    generate_faqs,
    generate_quiz,
    summarize_documents,
)
from src.embeddings import EmbeddingProvider, create_embedding_provider
from src.export_utils import export_chat_json, export_chat_markdown, export_chat_text
from src.llm_client import LLMClient, LLMClientError
from src.memory_builder import DocumentMemoryStore, build_document_memory
from src.models import ChatMessage, DocumentInfo, DocumentStatus
from src.pdf_processor import compute_doc_id, process_pdf
from src.rag_engine import RAGEngine
from src.styles import get_custom_css
from src.vector_store import VectorStore

st.set_page_config(
    page_title="DocuMind AI — Document Intelligence",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(get_custom_css(), unsafe_allow_html=True)


def _format_size(size_bytes: int) -> str:
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.2f} MB"


def _init_session_state() -> None:
    if "config" not in st.session_state:
        st.session_state.config = get_config()

    if "embedder" not in st.session_state:
        embedder, warn = create_embedding_provider(st.session_state.config)
        st.session_state.embedder = embedder
        st.session_state.embedder_warning = warn

    if "vector_store" not in st.session_state:
        data_dir: Path = st.session_state.config.data_dir
        loaded = VectorStore.load(data_dir)
        if loaded is not None and loaded.dimension == st.session_state.embedder.dimension:
            st.session_state.vector_store = loaded
        else:
            st.session_state.vector_store = VectorStore(
                dimension=st.session_state.embedder.dimension
            )

    if "memory_store" not in st.session_state:
        mem_store = DocumentMemoryStore.load(st.session_state.config.data_dir)
        # Backfill temporary memory for any persisted READY document missing it
        store: VectorStore = st.session_state.vector_store
        backfilled = False
        for doc_id, doc_info in store.documents.items():
            if doc_info.status == DocumentStatus.READY and not mem_store.has_memory(doc_id):
                doc_chunks = store.get_document_chunks(doc_id)
                mem = build_document_memory(
                    doc_info=doc_info,
                    chunks=doc_chunks,
                    llm_client=LLMClient(st.session_state.config),
                )
                mem_store.add_memory(mem)
                backfilled = True
        if backfilled:
            mem_store.save(st.session_state.config.data_dir)
        st.session_state.memory_store = mem_store

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    if "intel_cache" not in st.session_state:
        st.session_state.intel_cache = {}

    if "quiz_submitted" not in st.session_state:
        st.session_state.quiz_submitted = False

    if "processed_hashes" not in st.session_state:
        st.session_state.processed_hashes = set(st.session_state.vector_store.documents.keys())


def _rebuild_embedder_if_needed(new_config: AppConfig) -> None:
    """Re-initialize embedder if embedding provider or key changed."""
    old_cfg: AppConfig = st.session_state.config
    changed = (
        old_cfg.embedding_provider != new_config.embedding_provider
        or old_cfg.embedding_model != new_config.embedding_model
        or old_cfg.openai_api_key != new_config.openai_api_key
        or old_cfg.gemini_api_key != new_config.gemini_api_key
    )
    st.session_state.config = new_config
    if changed:
        embedder, warn = create_embedding_provider(new_config)
        if embedder.dimension != st.session_state.vector_store.dimension:
            rebuilt = VectorStore(dimension=embedder.dimension)
            rebuilt.save(new_config.data_dir)
            st.session_state.vector_store = rebuilt
            st.session_state.memory_store.clear()
            st.session_state.memory_store.save(new_config.data_dir)
            st.session_state.processed_hashes = set()
        st.session_state.embedder = embedder
        st.session_state.embedder_warning = warn


def _process_uploaded_files(uploaded_files: list) -> None:
    """Process uploaded PDFs with progress tracking and hash deduplication."""
    store: VectorStore = st.session_state.vector_store
    embedder: EmbeddingProvider = st.session_state.embedder
    cfg: AppConfig = st.session_state.config

    new_files = []
    for f in uploaded_files:
        file_bytes = f.getvalue()
        doc_id = compute_doc_id(file_bytes)
        if not store.has_document(doc_id):
            new_files.append((f.name, file_bytes, doc_id))

    if not new_files:
        return

    progress_bar = st.sidebar.progress(0.0, text="Preparing documents...")
    total = len(new_files)

    for idx, (file_name, file_bytes, doc_id) in enumerate(new_files):
        base_pct = idx / total
        span = 1.0 / total

        def _on_progress(sub_pct: float, msg: str) -> None:
            progress_bar.progress(min(1.0, base_pct + sub_pct * span), text=msg)

        doc_info, chunks = process_pdf(
            file_name=file_name,
            file_bytes=file_bytes,
            max_file_size_bytes=cfg.max_file_size_bytes,
            chunk_size=cfg.chunk_size,
            chunk_overlap=cfg.chunk_overlap,
            progress_callback=_on_progress,
        )

        if doc_info.status == DocumentStatus.READY and chunks:
            progress_bar.progress(
                min(1.0, base_pct + 0.9 * span),
                text=f"Generating embeddings for {file_name}...",
            )
            try:
                vectors = embedder.embed_documents([c.text for c in chunks])
            except Exception as exc:
                progress_bar.empty()
                st.sidebar.error(f"Embedding failed for {file_name}: {exc}")
                return
            if vectors.shape[1] != store.dimension:
                store = VectorStore(dimension=vectors.shape[1])
                st.session_state.vector_store = store
                st.session_state.memory_store.clear()
                st.session_state.processed_hashes = set()
            store.add_document(doc_info, chunks, vectors)

            memory_store: DocumentMemoryStore = st.session_state.memory_store
            if not memory_store.has_memory(doc_id):
                progress_bar.progress(
                    min(1.0, base_pct + 0.95 * span),
                    text=f"Building Temporary Document Memory for {file_name}...",
                )
                mem = build_document_memory(
                    doc_info=doc_info,
                    chunks=chunks,
                    llm_client=LLMClient(cfg),
                )
                memory_store.add_memory(mem)
        else:
            # Record non-ready docs (scanned/empty/corrupted) so user sees status
            store.add_document(doc_info, [], embedder.embed_documents([]))

        st.session_state.processed_hashes.add(doc_id)

    store.save(cfg.data_dir)
    st.session_state.memory_store.save(cfg.data_dir)
    progress_bar.progress(1.0, text="Document processing complete!")
    progress_bar.empty()


def _render_sidebar() -> list[str]:
    """Render sidebar controls, document upload, library, filtering, and settings."""
    store: VectorStore = st.session_state.vector_store
    cfg: AppConfig = st.session_state.config

    with st.sidebar:
        st.markdown("## 📂 Document Workspace")
        uploaded_files = st.file_uploader(
            "Upload PDF documents",
            type=["pdf"],
            accept_multiple_files=True,
            help=f"Upload one or more text-searchable PDFs (max {cfg.max_file_size_mb} MB each).",
        )

        if uploaded_files:
            _process_uploaded_files(uploaded_files)

        # Document Library
        docs: dict[str, DocumentInfo] = store.documents
        if docs:
            st.markdown(f"### 📚 Library ({len(docs)})")
            for doc_id, doc in list(docs.items()):
                badge_cls = (
                    "badge-ready"
                    if doc.status == DocumentStatus.READY
                    else "badge-warn"
                    if doc.status in (DocumentStatus.SCANNED, DocumentStatus.EMPTY)
                    else "badge-error"
                )
                col_info, col_del = st.columns([0.82, 0.18])
                with col_info:
                    safe_name = html.escape(doc.file_name)
                    safe_status = html.escape(doc.status.value.upper())
                    mem = st.session_state.memory_store.get_memory(doc_id)
                    mem_line = (
                        f"🧠 Memory Ready ({mem.summary_mode.upper()}) · {mem.extracted_record_count} facts/records"
                        if mem is not None
                        else "🧠 Memory: Not built"
                    )
                    st.markdown(
                        f"""
                        <div class="doc-card">
                            <div class="doc-card-title">📄 {safe_name}</div>
                            <div class="doc-card-meta">
                                <span class="{badge_cls}">{safe_status}</span>
                                &nbsp;{_format_size(doc.file_size_bytes)} · {doc.page_count}p · {doc.chunk_count} chunks
                            </div>
                            <div class="doc-card-meta" style="margin-top:0.2rem;">{mem_line}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    if doc.status != DocumentStatus.READY and doc.status_message:
                        st.caption(f"⚠️ {doc.status_message}")
                with col_del:
                    if st.button("🗑️", key=f"del_{doc_id}", help=f"Remove {doc.file_name}"):
                        store.remove_document(doc_id)
                        st.session_state.memory_store.remove_memory(doc_id)
                        store.save(cfg.data_dir)
                        st.session_state.memory_store.save(cfg.data_dir)
                        st.session_state.intel_cache.clear()
                        st.rerun()
        else:
            st.info("Upload one or more PDF files above to get started.")

        # Multi-document Filter
        ready_docs = [d for d in docs.values() if d.status == DocumentStatus.READY]
        selected_doc_ids: list[str] = []
        if ready_docs:
            st.markdown("### 🎯 Search Scope")
            name_to_id = {f"{d.file_name} ({d.page_count}p)": d.doc_id for d in ready_docs}
            all_labels = list(name_to_id.keys())
            chosen_labels = st.multiselect(
                "Filter documents to search",
                options=all_labels,
                default=all_labels,
                help="Restrict Q&A to specific PDFs or keep all selected for cross-document intelligence.",
            )
            selected_doc_ids = [name_to_id[lbl] for lbl in chosen_labels]

        st.divider()

        # Settings Expander
        with st.expander("⚙️ AI & Retrieval Settings", expanded=not cfg.has_valid_llm_credentials()):
            provider = st.selectbox(
                "LLM Provider",
                options=["openai", "gemini", "openai_compatible"],
                index=["openai", "gemini", "openai_compatible"].index(
                    cfg.llm_provider if cfg.llm_provider in ("openai", "gemini", "openai_compatible") else "openai"
                ),
            )
            openai_key = cfg.openai_api_key
            openai_model = cfg.openai_model
            openai_base = cfg.openai_base_url
            gemini_key = cfg.gemini_api_key
            gemini_model = cfg.gemini_model

            if provider in ("openai", "openai_compatible"):
                openai_key = st.text_input(
                    "OpenAI API Key",
                    value=cfg.openai_api_key,
                    type="password",
                    placeholder="sk-...",
                )
                openai_model = st.text_input("Model Name", value=cfg.openai_model)
                if provider == "openai_compatible":
                    openai_base = st.text_input(
                        "Base URL",
                        value=cfg.openai_base_url,
                        placeholder="https://api.groq.com/openai/v1",
                    )
            else:
                gemini_key = st.text_input(
                    "Gemini API Key",
                    value=cfg.gemini_api_key,
                    type="password",
                    placeholder="AIza...",
                )
                gemini_model = st.text_input("Gemini Model", value=cfg.gemini_model)

            emb_options = ["sentence_transformers", "openai", "gemini", "tfidf"]
            emb_default = (
                cfg.embedding_provider if cfg.embedding_provider in emb_options else "sentence_transformers"
            )
            emb_provider = st.selectbox(
                "Embedding Provider",
                options=emb_options,
                index=emb_options.index(emb_default),
            )
            top_k = st.slider("Retrieved Chunks (Top-K)", min_value=2, max_value=12, value=cfg.top_k_chunks)
            min_score = st.slider(
                "Min Relevance Threshold",
                min_value=0.05,
                max_value=0.70,
                value=float(cfg.min_similarity_score),
                step=0.02,
            )

            default_emb_models = {
                "gemini": "gemini-embedding-001",
                "openai": "text-embedding-3-small",
                "sentence_transformers": "all-MiniLM-L6-v2",
                "tfidf": "",
            }
            next_emb_model = (
                default_emb_models.get(emb_provider, cfg.embedding_model)
                if emb_provider != cfg.embedding_provider
                else cfg.embedding_model
            )

            updated_cfg = AppConfig(
                llm_provider=provider,
                openai_api_key=openai_key.strip(),
                openai_model=openai_model.strip() or "gpt-4o-mini",
                openai_base_url=openai_base.strip(),
                gemini_api_key=gemini_key.strip(),
                gemini_model=gemini_model.strip() or "gemini-2.5-flash",
                embedding_provider=emb_provider,
                embedding_model=next_emb_model,
                max_file_size_mb=cfg.max_file_size_mb,
                chunk_size=cfg.chunk_size,
                chunk_overlap=cfg.chunk_overlap,
                top_k_chunks=top_k,
                min_similarity_score=min_score,
                data_dir=cfg.data_dir,
            )
            _rebuild_embedder_if_needed(updated_cfg)

        if st.session_state.embedder_warning:
            st.caption(f"ℹ️ {st.session_state.embedder_warning}")

    return selected_doc_ids


def _render_header() -> None:
    store: VectorStore = st.session_state.vector_store
    embedder: EmbeddingProvider = st.session_state.embedder
    ready_docs = [d for d in store.documents.values() if d.status == DocumentStatus.READY]
    total_pages = sum(d.page_count for d in ready_docs)

    st.markdown(
        f"""
        <div class="documind-header">
            <div>
                <div class="documind-title">🧠 DocuMind AI</div>
                <div class="documind-subtitle">
                    Document Intelligence &amp; Grounded RAG Assistant with Verified Page Citations
                </div>
            </div>
            <div class="documind-badges">
                <span class="stat-pill">📄 {len(ready_docs)} Active PDFs</span>
                <span class="stat-pill">📑 {total_pages} Pages</span>
                <span class="stat-pill">🧩 {store.total_chunks} Chunks</span>
                <span class="stat-pill">⚡ {html.escape(embedder.provider_name)}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_citations(msg: ChatMessage, msg_idx: int) -> None:
    if not msg.citations:
        return
    st.markdown("**📚 Verified Sources**")
    for cit in msg.citations:
        safe_doc = html.escape(cit.doc_name)
        safe_excerpt = html.escape(cit.excerpt)
        st.markdown(
            f"""
            <div class="citation-card">
                <div class="citation-header">
                    [{cit.citation_id}] {safe_doc} — Page {cit.page_number}
                    <span style="font-weight:400; opacity:0.8;">(Relevance: {cit.score:.0%})</span>
                </div>
                <div class="citation-excerpt">"{safe_excerpt}"</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.expander(
            f"Inspect source text: [{cit.citation_id}] {cit.doc_name} (p. {cit.page_number})",
            expanded=False,
        ):
            st.text(cit.full_text)


def _handle_user_question(question: str, selected_doc_ids: list[str]) -> None:
    cfg: AppConfig = st.session_state.config
    store: VectorStore = st.session_state.vector_store
    embedder: EmbeddingProvider = st.session_state.embedder
    llm_client = LLMClient(cfg)

    if not selected_doc_ids:
        st.warning("Please upload and select at least one ready PDF document in the sidebar.")
        return

    if not llm_client.is_configured:
        st.error(
            f"Missing API key for **{cfg.llm_provider}**. "
            "Open **⚙️ AI & Retrieval Settings** in the sidebar to enter your key."
        )
        return

    user_msg = ChatMessage(role="user", content=question)
    st.session_state.chat_history.append(user_msg)

    engine = RAGEngine(
        vector_store=store,
        embedder=embedder,
        llm_client=llm_client,
        memory_store=st.session_state.memory_store,
        top_k=cfg.top_k_chunks,
        min_similarity_score=cfg.min_similarity_score,
    )

    with st.spinner("Searching documents and synthesizing grounded answer..."):
        try:
            assistant_msg = engine.answer_question(
                question=question,
                chat_history=st.session_state.chat_history[:-1],
                doc_ids_filter=selected_doc_ids,
            )
            st.session_state.chat_history.append(assistant_msg)
        except LLMClientError as exc:
            st.session_state.chat_history.pop()
            st.error(str(exc))
        except Exception as exc:
            st.session_state.chat_history.pop()
            st.error(f"Unexpected error during RAG execution: {exc}")


def _render_chat_tab(selected_doc_ids: list[str]) -> None:
    history: list[ChatMessage] = st.session_state.chat_history

    # Top controls row
    col_scope, col_export, col_clear = st.columns([0.56, 0.28, 0.16])
    with col_scope:
        if selected_doc_ids:
            names = [
                st.session_state.vector_store.documents[d].file_name
                for d in selected_doc_ids
                if d in st.session_state.vector_store.documents
            ]
            st.caption(f"🔍 Searching across: **{', '.join(names)}**")
        else:
            st.caption("🔍 No active documents selected.")

    with col_export:
        if history:
            with st.popover("⬇️ Export Chat", use_container_width=True):
                st.download_button(
                    "Download Markdown (.md)",
                    data=export_chat_markdown(history),
                    file_name="documind_chat.md",
                    mime="text/markdown",
                    use_container_width=True,
                )
                st.download_button(
                    "Download JSON (.json)",
                    data=export_chat_json(history),
                    file_name="documind_chat.json",
                    mime="application/json",
                    use_container_width=True,
                )
                st.download_button(
                    "Download Plain Text (.txt)",
                    data=export_chat_text(history),
                    file_name="documind_chat.txt",
                    mime="text/plain",
                    use_container_width=True,
                )

    with col_clear:
        if history and st.button("🧹 Clear Chat", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()

    # Starter prompts when empty
    if not history and selected_doc_ids:
        st.markdown("#### 💡 Try asking:")
        s_cols = st.columns(3)
        suggestions = [
            "What are the main findings or conclusions in the uploaded documents?",
            "Summarize the key methodologies or requirements described.",
        ]
        if len(selected_doc_ids) > 1:
            suggestions.append("Compare and contrast the key points across the selected documents.")
        else:
            suggestions.append("What definitions, metrics, or timelines are mentioned?")

        for idx, suggestion in enumerate(suggestions):
            if s_cols[idx].button(suggestion, use_container_width=True, key=f"suggest_{idx}"):
                _handle_user_question(suggestion, selected_doc_ids)
                st.rerun()

    # Display messages
    for idx, msg in enumerate(history):
        with st.chat_message(msg.role):
            st.markdown(msg.content)
            if msg.role == "assistant":
                _render_citations(msg, idx)

    # Chat input
    prompt = st.chat_input("Ask a question about your uploaded PDFs...")
    if prompt:
        _handle_user_question(prompt, selected_doc_ids)
        st.rerun()


def _render_intelligence_tab(selected_doc_ids: list[str]) -> None:
    store: VectorStore = st.session_state.vector_store
    cfg: AppConfig = st.session_state.config
    llm_client = LLMClient(cfg)

    if not selected_doc_ids:
        st.info("Upload and select at least one ready PDF document in the sidebar to run Document Intelligence.")
        return

    if not llm_client.is_configured:
        st.warning(
            f"Configure your **{cfg.llm_provider}** API key in **⚙️ AI & Retrieval Settings** "
            "to generate summaries, key points, glossaries, FAQs, and quizzes."
        )
        return

    chunks = store.get_chunks_for_documents(selected_doc_ids)
    scope_key = "_".join(sorted(selected_doc_ids))

    sub_summary, sub_keys, sub_terms, sub_faq, sub_quiz = st.tabs(
        ["📝 Summary", "🎯 Key Points", "📖 Glossary & Terms", "❓ FAQs", "🎓 Interactive Quiz"]
    )

    with sub_summary:
        if st.button("Generate Executive Summary", type="primary", key="btn_summary"):
            with st.spinner("Synthesizing document summary..."):
                try:
                    st.session_state.intel_cache[f"summary_{scope_key}"] = summarize_documents(
                        chunks, llm_client
                    )
                except LLMClientError as exc:
                    st.error(str(exc))
        summary_text = st.session_state.intel_cache.get(f"summary_{scope_key}")
        if summary_text:
            st.markdown(summary_text)

    with sub_keys:
        if st.button("Extract Important Key Points", type="primary", key="btn_keypoints"):
            with st.spinner("Extracting key points..."):
                try:
                    st.session_state.intel_cache[f"keypoints_{scope_key}"] = extract_key_points(
                        chunks, llm_client
                    )
                except LLMClientError as exc:
                    st.error(str(exc))
        kp_text = st.session_state.intel_cache.get(f"keypoints_{scope_key}")
        if kp_text:
            st.markdown(kp_text)

    with sub_terms:
        max_terms = st.slider("Max terms to extract", 5, 20, 10, key="slider_terms")
        if st.button("Extract Definitions & Terms", type="primary", key="btn_terms"):
            with st.spinner("Extracting terminology & definitions..."):
                try:
                    st.session_state.intel_cache[f"terms_{scope_key}"] = extract_glossary(
                        chunks, llm_client, max_terms=max_terms
                    )
                except Exception as exc:
                    st.error(f"Could not extract glossary: {exc}")
        terms = st.session_state.intel_cache.get(f"terms_{scope_key}", [])
        for item in terms:
            st.markdown(
                f"""
                <div class="intel-card">
                    <h4>{html.escape(item.term)}</h4>
                    <div>{html.escape(item.definition)}</div>
                    <div class="source-tag">📄 {html.escape(item.doc_name)} · Page {item.page_number}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with sub_faq:
        faq_count = st.slider("Number of FAQs", 3, 12, 6, key="slider_faqs")
        if st.button("Generate FAQs", type="primary", key="btn_faqs"):
            with st.spinner("Generating FAQs from documents..."):
                try:
                    st.session_state.intel_cache[f"faqs_{scope_key}"] = generate_faqs(
                        chunks, llm_client, count=faq_count
                    )
                except Exception as exc:
                    st.error(f"Could not generate FAQs: {exc}")
        faqs = st.session_state.intel_cache.get(f"faqs_{scope_key}", [])
        for idx, faq in enumerate(faqs, start=1):
            with st.expander(f"Q{idx}: {faq.question}", expanded=idx == 1):
                st.markdown(faq.answer)
                st.caption(f"📄 Source: {faq.doc_name} (Page {faq.page_number})")

    with sub_quiz:
        quiz_count = st.slider("Number of Quiz Questions", 3, 10, 5, key="slider_quiz")
        if st.button("Generate Multiple-Choice Quiz", type="primary", key="btn_quiz"):
            with st.spinner("Creating comprehension quiz..."):
                try:
                    st.session_state.intel_cache[f"quiz_{scope_key}"] = generate_quiz(
                        chunks, llm_client, count=quiz_count
                    )
                    st.session_state.quiz_submitted = False
                except Exception as exc:
                    st.error(f"Could not generate quiz: {exc}")

        questions = st.session_state.intel_cache.get(f"quiz_{scope_key}", [])
        if questions:
            user_answers: dict[int, int] = {}
            for idx, q in enumerate(questions):
                st.markdown(f"**Q{idx + 1}. {q.question}**")
                choice = st.radio(
                    label=f"Select answer for Q{idx + 1}",
                    options=list(range(len(q.options))),
                    format_func=lambda opt_i, opts=q.options: opts[opt_i],
                    key=f"quiz_{scope_key}_{idx}",
                    label_visibility="collapsed",
                )
                user_answers[idx] = choice

            if st.button("Check Quiz Answers", key="btn_check_quiz"):
                st.session_state.quiz_submitted = True

            if st.session_state.quiz_submitted:
                score = sum(
                    1 for idx, q in enumerate(questions) if user_answers.get(idx) == q.correct_index
                )
                st.success(f"Your Score: **{score} / {len(questions)}** ({score / len(questions):.0%})")
                for idx, q in enumerate(questions):
                    is_correct = user_answers.get(idx) == q.correct_index
                    icon = "✅" if is_correct else "❌"
                    correct_text = q.options[q.correct_index]
                    st.markdown(
                        f"{icon} **Q{idx + 1}**: Correct answer is **{correct_text}**  \n"
                        f"_{q.explanation}_  \n"
                        f"<span style='font-size:0.8rem;opacity:0.75;'>📄 {html.escape(q.doc_name)} (Page {q.page_number})</span>",
                        unsafe_allow_html=True,
                    )


def main() -> None:
    _init_session_state()
    selected_doc_ids = _render_sidebar()
    _render_header()

    tab_chat, tab_intel = st.tabs(["💬 AI Chat & Citations", "🧠 Document Intelligence"])
    with tab_chat:
        _render_chat_tab(selected_doc_ids)
    with tab_intel:
        _render_intelligence_tab(selected_doc_ids)


if __name__ == "__main__":
    main()
