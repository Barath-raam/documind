"""Tests for GeminiEmbeddingProvider normalization, dimension handling, and error handling."""

from __future__ import annotations

from types import SimpleNamespace
import numpy as np
import pytest

from src.config import AppConfig
from src.embeddings import (
    DEFAULT_GEMINI_EMBEDDING_MODEL,
    GeminiEmbeddingProvider,
    create_embedding_provider,
)


class _FakeModels:
    def __init__(self, dim: int = 3072, should_fail: bool = False) -> None:
        self.dim = dim
        self.should_fail = should_fail
        self.called_models: list[str] = []

    def embed_content(self, model: str, contents: str):
        self.called_models.append(model)
        if self.should_fail:
            from google.genai import errors as genai_errors

            raise genai_errors.APIError(
                400,
                {"error": {"message": "unexpected model name format", "status": "INVALID_ARGUMENT"}},
            )
        vec = [1.0] + [0.0] * (self.dim - 1)
        return SimpleNamespace(embeddings=[SimpleNamespace(values=vec)])


def test_gemini_model_normalization_and_same_model_for_docs_and_query() -> None:
    for raw_model in (
        "gemini-embedding-001",
        "models/gemini-embedding-001",
        "text-embedding-004",
        "all-MiniLM-L6-v2",
        "",
    ):
        provider = GeminiEmbeddingProvider(api_key="dummy-test-key", model=raw_model)
        assert provider.model_name == DEFAULT_GEMINI_EMBEDDING_MODEL
        assert provider.dimension == 3072

        fake_models = _FakeModels(dim=3072)
        provider._client = SimpleNamespace(models=fake_models)  # type: ignore[assignment]

        doc_vecs = provider.embed_documents(["Sample document chunk."])
        query_vec = provider.embed_query("Sample query?")

        assert doc_vecs.shape == (1, 3072)
        assert query_vec.shape == (1, 3072)
        assert np.isclose(np.linalg.norm(doc_vecs[0]), 1.0)
        assert fake_models.called_models == [
            "gemini-embedding-001",
            "gemini-embedding-001",
        ]


def test_gemini_embedding_api_error_handling() -> None:
    provider = GeminiEmbeddingProvider(api_key="dummy-test-key", model="gemini-embedding-001")
    provider._client = SimpleNamespace(models=_FakeModels(should_fail=True))  # type: ignore[assignment]

    with pytest.raises(RuntimeError, match="Gemini embedding API error for model 'gemini-embedding-001'"):
        provider.embed_documents(["Test text"])


def test_create_embedding_provider_normalizes_foreign_model_for_gemini() -> None:
    cfg = AppConfig(
        embedding_provider="gemini",
        embedding_model="all-MiniLM-L6-v2",
        gemini_api_key="dummy-test-key",
    )
    embedder, warn = create_embedding_provider(cfg)
    assert warn == ""
    assert isinstance(embedder, GeminiEmbeddingProvider)
    assert embedder.model_name == "gemini-embedding-001"
    assert embedder.dimension == 3072
