"""Embedding providers for DocuMind AI (SentenceTransformers, OpenAI, Gemini, and local Hashing fallback)."""

from __future__ import annotations

from abc import ABC, abstractmethod
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

from src.config import AppConfig


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize rows of a 2D float32 array for cosine similarity via inner product."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (arr / norms).astype(np.float32)


class EmbeddingProvider(ABC):
    """Abstract base class for text embedding providers."""

    provider_name: str = "base"
    model_name: str = ""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Return embedding vector dimension."""

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Embed a list of document texts into a (N, D) float32 normalized array."""

    def embed_query(self, text: str) -> np.ndarray:
        """Embed a single query string into a (1, D) float32 normalized array."""
        return self.embed_documents([text])


class SentenceTransformerEmbeddingProvider(EmbeddingProvider):
    """Local embeddings using sentence-transformers."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer

        self.provider_name = "sentence_transformers"
        self.model_name = model_name
        self._model = SentenceTransformer(model_name)
        self._dim = int(self._model.get_sentence_embedding_dimension())

    @property
    def dimension(self) -> int:
        return self._dim

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        vecs = self._model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
        return np.asarray(vecs, dtype=np.float32)


class OpenAIEmbeddingProvider(EmbeddingProvider):
    """API embeddings using OpenAI or OpenAI-compatible endpoint."""

    def __init__(
        self,
        api_key: str,
        model: str = "text-embedding-3-small",
        base_url: str = "",
    ) -> None:
        from openai import OpenAI

        self.provider_name = "openai"
        self.model_name = model
        kwargs: dict = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        self._client = OpenAI(**kwargs)
        self._dim = 1536 if "small" in model else 3072 if "large" in model else 1536

    @property
    def dimension(self) -> int:
        return self._dim

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        all_vecs: list[list[float]] = []
        batch_size = 64
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            resp = self._client.embeddings.create(model=self.model_name, input=batch)
            for item in resp.data:
                all_vecs.append(item.embedding)
        arr = _l2_normalize(np.array(all_vecs, dtype=np.float32))
        self._dim = arr.shape[1]
        return arr


DEFAULT_GEMINI_EMBEDDING_MODEL = "gemini-embedding-001"
_DEPRECATED_OR_FOREIGN_GEMINI_MODELS = {
    "",
    "text-embedding-004",
    "embedding-001",
    "all-minilm-l6-v2",
    "text-embedding-3-small",
    "text-embedding-3-large",
}


def _normalize_gemini_embedding_model(model: str) -> str:
    """Normalize Gemini embedding model identifier to a supported model name."""
    cleaned = (model or "").strip()
    if cleaned.startswith("models/"):
        cleaned = cleaned[len("models/") :].strip()
    if cleaned.lower() in _DEPRECATED_OR_FOREIGN_GEMINI_MODELS:
        return DEFAULT_GEMINI_EMBEDDING_MODEL
    return cleaned


class GeminiEmbeddingProvider(EmbeddingProvider):
    """API embeddings using Google Gemini GenAI SDK."""

    def __init__(self, api_key: str, model: str = DEFAULT_GEMINI_EMBEDDING_MODEL) -> None:
        from google import genai

        self.provider_name = "gemini"
        self.model_name = _normalize_gemini_embedding_model(model)
        self._client = genai.Client(api_key=api_key)
        self._dim = 3072

    @property
    def dimension(self) -> int:
        return self._dim

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)

        from google.genai import errors as genai_errors

        all_vecs: list[list[float]] = []
        for text in texts:
            try:
                resp = self._client.models.embed_content(
                    model=self.model_name,
                    contents=text,
                )
            except genai_errors.APIError as exc:
                raise RuntimeError(
                    f"Gemini embedding API error for model '{self.model_name}': {exc.message}"
                ) from exc
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to generate Gemini embeddings using '{self.model_name}': {exc}"
                ) from exc

            if not getattr(resp, "embeddings", None):
                raise RuntimeError(
                    f"Gemini embedding API returned no embeddings for model '{self.model_name}'."
                )
            all_vecs.append(list(resp.embeddings[0].values))

        arr = _l2_normalize(np.array(all_vecs, dtype=np.float32))
        self._dim = arr.shape[1]
        return arr

    def embed_query(self, text: str) -> np.ndarray:
        """Embed a single query using the exact same Gemini embedding model."""
        return self.embed_documents([text])


class LocalHashingEmbeddingProvider(EmbeddingProvider):
    """
    Zero-dependency, stateless local embedding fallback using n-gram HashingVectorizer.
    Produces L2-normalized dense float32 vectors suitable for FAISS cosine search.
    """

    def __init__(self, n_features: int = 512) -> None:
        self.provider_name = "local_hashing"
        self.model_name = f"hashing-ngram-{n_features}"
        self._dim = n_features
        self._word_vec = HashingVectorizer(
            n_features=n_features,
            analyzer="word",
            ngram_range=(1, 2),
            alternate_sign=False,
            norm="l2",
        )
        self._char_vec = HashingVectorizer(
            n_features=n_features,
            analyzer="char_wb",
            ngram_range=(3, 4),
            alternate_sign=False,
            norm="l2",
        )

    @property
    def dimension(self) -> int:
        return self._dim

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        w = self._word_vec.transform(texts).toarray()
        c = self._char_vec.transform(texts).toarray()
        combined = 0.7 * w + 0.3 * c
        return _l2_normalize(combined)


def create_embedding_provider(config: AppConfig) -> tuple[EmbeddingProvider, str]:
    """
    Create the configured embedding provider, returning (provider, warning_message).
    Falls back cleanly to LocalHashingEmbeddingProvider if optional packages or keys are absent.
    """
    provider = config.embedding_provider

    if provider == "openai":
        if config.openai_api_key:
            try:
                return (
                    OpenAIEmbeddingProvider(
                        api_key=config.openai_api_key,
                        model=config.embedding_model or "text-embedding-3-small",
                        base_url=config.openai_base_url,
                    ),
                    "",
                )
            except Exception as exc:
                return LocalHashingEmbeddingProvider(), f"OpenAI embeddings unavailable ({exc}); using local fallback."
        return LocalHashingEmbeddingProvider(), "OPENAI_API_KEY not set; using local hashing embeddings."

    if provider == "gemini":
        if config.gemini_api_key:
            try:
                return (
                    GeminiEmbeddingProvider(
                        api_key=config.gemini_api_key,
                        model=config.embedding_model or DEFAULT_GEMINI_EMBEDDING_MODEL,
                    ),
                    "",
                )
            except Exception as exc:
                return LocalHashingEmbeddingProvider(), f"Gemini embeddings unavailable ({exc}); using local fallback."
        return LocalHashingEmbeddingProvider(), "GEMINI_API_KEY not set; using local hashing embeddings."

    if provider == "sentence_transformers":
        try:
            return (
                SentenceTransformerEmbeddingProvider(
                    model_name=config.embedding_model or "all-MiniLM-L6-v2"
                ),
                "",
            )
        except ImportError:
            return (
                LocalHashingEmbeddingProvider(),
                "sentence-transformers is not installed; using local n-gram hashing embeddings.",
            )
        except Exception as exc:
            return (
                LocalHashingEmbeddingProvider(),
                f"Could not load SentenceTransformer ({exc}); using local n-gram hashing embeddings.",
            )

    return LocalHashingEmbeddingProvider(), ""
