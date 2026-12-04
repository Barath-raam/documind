"""Custom CSS styling for DocuMind AI Streamlit interface."""

from __future__ import annotations


def get_custom_css() -> str:
    return """
<style>
/* Global Layout & Typography */
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
    max-width: 1280px;
}

/* Brand Header Banner */
.documind-header {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 55%, #1d4ed8 100%);
    border-radius: 16px;
    padding: 1.4rem 1.75rem;
    margin-bottom: 1.25rem;
    color: #f8fafc;
    box-shadow: 0 10px 25px -10px rgba(15, 23, 42, 0.45);
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
}

.documind-title {
    font-size: 1.75rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    margin: 0;
    color: #ffffff;
}

.documind-subtitle {
    font-size: 0.92rem;
    color: #cbd5e1;
    margin: 0.25rem 0 0 0;
}

.documind-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
}

.stat-pill {
    background: rgba(255, 255, 255, 0.12);
    border: 1px solid rgba(255, 255, 255, 0.18);
    border-radius: 999px;
    padding: 0.35rem 0.8rem;
    font-size: 0.8rem;
    font-weight: 500;
    color: #f1f5f9;
    backdrop-filter: blur(6px);
}

/* Document Cards in Sidebar */
.doc-card {
    border: 1px solid rgba(148, 163, 184, 0.28);
    border-radius: 10px;
    padding: 0.65rem 0.75rem;
    margin-bottom: 0.5rem;
    background: rgba(148, 163, 184, 0.06);
}

.doc-card-title {
    font-weight: 600;
    font-size: 0.86rem;
    word-break: break-word;
    margin-bottom: 0.2rem;
}

.doc-card-meta {
    font-size: 0.75rem;
    opacity: 0.8;
}

.badge-ready {
    display: inline-block;
    background: #dcfce7;
    color: #166534;
    font-size: 0.7rem;
    font-weight: 600;
    padding: 0.12rem 0.45rem;
    border-radius: 999px;
}

.badge-warn {
    display: inline-block;
    background: #fef3c7;
    color: #92400e;
    font-size: 0.7rem;
    font-weight: 600;
    padding: 0.12rem 0.45rem;
    border-radius: 999px;
}

.badge-error {
    display: inline-block;
    background: #fee2e2;
    color: #991b1b;
    font-size: 0.7rem;
    font-weight: 600;
    padding: 0.12rem 0.45rem;
    border-radius: 999px;
}

/* Citation Cards */
.citation-card {
    border-left: 4px solid #2563eb;
    background: rgba(37, 99, 235, 0.06);
    border-radius: 0 10px 10px 0;
    padding: 0.75rem 0.9rem;
    margin: 0.45rem 0;
}

.citation-header {
    font-size: 0.82rem;
    font-weight: 600;
    color: #1d4ed8;
    margin-bottom: 0.3rem;
}

.citation-excerpt {
    font-size: 0.84rem;
    line-height: 1.45;
    font-style: italic;
    opacity: 0.92;
}

/* Feature Cards */
.intel-card {
    border: 1px solid rgba(148, 163, 184, 0.28);
    border-radius: 12px;
    padding: 0.9rem 1rem;
    margin-bottom: 0.75rem;
    background: rgba(148, 163, 184, 0.05);
}

.intel-card h4 {
    margin: 0 0 0.35rem 0;
    font-size: 1rem;
}

.source-tag {
    font-size: 0.74rem;
    opacity: 0.75;
    margin-top: 0.35rem;
}

/* Responsive adjustments */
@media (max-width: 768px) {
    .documind-header {
        padding: 1rem 1.1rem;
    }
    .documind-title {
        font-size: 1.35rem;
    }
}
</style>
"""
