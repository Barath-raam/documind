"""Pure-Python BM25Okapi keyword retriever for DocumentChunks."""

from __future__ import annotations

import math
import re
from collections import Counter

from src.models import DocumentChunk, RetrievedChunk

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
        "have", "how", "in", "is", "it", "of", "on", "or", "that", "the", "this",
        "to", "was", "were", "what", "when", "where", "which", "who", "will", "with",
    }
)


def _tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]


class BM25Retriever:
    """BM25Okapi keyword search over indexed document chunks with doc-level filtering."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b

    def search(
        self,
        query: str,
        chunks: list[DocumentChunk],
        top_k: int = 8,
        doc_ids_filter: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        if not chunks or not query.strip():
            return []

        allowed = set(doc_ids_filter) if doc_ids_filter else None
        candidates = (
            [c for c in chunks if c.doc_id in allowed] if allowed is not None else chunks
        )
        if not candidates:
            return []

        query_tokens = _tokenize(query)
        if not query_tokens:
            return []

        tokenized_docs = [_tokenize(c.text) for c in candidates]
        n_docs = len(tokenized_docs)
        avg_dl = sum(len(d) for d in tokenized_docs) / max(1, n_docs)

        df: Counter[str] = Counter()
        doc_tfs: list[Counter[str]] = []
        for doc_toks in tokenized_docs:
            tf = Counter(doc_toks)
            doc_tfs.append(tf)
            for term in tf:
                df[term] += 1

        scores: list[tuple[int, float]] = []
        for idx, (doc_toks, tf) in enumerate(zip(tokenized_docs, doc_tfs)):
            dl = len(doc_toks)
            if dl == 0:
                continue
            score = 0.0
            for q_term in query_tokens:
                freq = tf.get(q_term, 0)
                if freq == 0:
                    continue
                n_q = df.get(q_term, 0)
                idf = math.log((n_docs - n_q + 0.5) / (n_q + 0.5) + 1.0)
                denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / avg_dl))
                score += idf * ((freq * (self.k1 + 1.0)) / denom)
            if score > 0.0:
                scores.append((idx, score))

        if not scores:
            return []

        scores.sort(key=lambda x: x[1], reverse=True)
        max_score = scores[0][1] or 1.0
        results: list[RetrievedChunk] = []
        for idx, raw_score in scores[:top_k]:
            # Normalize to (0, 1] for fusion & display
            norm_score = min(1.0, raw_score / max_score)
            results.append(RetrievedChunk(chunk=candidates[idx], score=norm_score))
        return results
