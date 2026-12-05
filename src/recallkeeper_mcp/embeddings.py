from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field

import numpy as np

from recallkeeper_mcp.config import EMBEDDING_MODEL

logger = logging.getLogger(__name__)


@dataclass
class EmbeddingService:
    model_name: str
    enabled: bool
    _model: object | None = None
    last_error: str | None = None
    _embed_lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)
    _load_lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    @staticmethod
    def _new_model(local_files_only: bool) -> object:
        """The only place that imports fastembed and builds the model."""
        from fastembed import TextEmbedding

        return TextEmbedding(model_name=EMBEDDING_MODEL, local_files_only=local_files_only)

    @classmethod
    def _load(cls, allow_download: bool) -> tuple[object | None, str | None]:
        """Try the local cache first, then (if allowed) the network. Never raises."""
        try:
            model = cls._new_model(local_files_only=True)
            logger.info("Embedding model loaded from local cache: %s", EMBEDDING_MODEL)
            return model, None
        except Exception as exc:  # noqa: BLE001 - degrade to keyword-only search
            local_err = f"{type(exc).__name__}: {exc}"
        if not allow_download:
            logger.warning("Embeddings disabled, model not cached (%s)", local_err)
            return None, local_err
        try:
            model = cls._new_model(local_files_only=False)
            logger.info("Embedding model loaded after download: %s", EMBEDDING_MODEL)
            return model, None
        except Exception as exc:  # noqa: BLE001
            err = f"{type(exc).__name__}: {exc}"
            logger.warning("Embeddings disabled (%s)", err)
            return None, err

    @classmethod
    def create(cls, allow_download: bool = True) -> EmbeddingService:
        model, err = cls._load(allow_download)
        return cls(
            model_name=EMBEDDING_MODEL,
            enabled=model is not None,
            _model=model,
            last_error=err,
        )

    def try_load(self, allow_download: bool) -> bool:
        """Load the model if not yet enabled. Safe to call from a background thread."""
        with self._load_lock:
            if self.enabled:
                return True
            model, err = self._load(allow_download)
            self.last_error = err
            if model is not None:
                self._model = model
                self.enabled = True
            return self.enabled

    def embed(self, texts: list[str]) -> list[np.ndarray]:
        if not self.enabled or self._model is None or not texts:
            return []
        with self._embed_lock:
            vectors = list(self._model.embed(texts))  # type: ignore[attr-defined]
        return [np.asarray(v, dtype=np.float32) for v in vectors]

    def embed_one(self, text: str) -> np.ndarray | None:
        vecs = self.embed([text])
        return vecs[0] if vecs else None


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


def pack_vector(vec: np.ndarray) -> bytes:
    return vec.astype(np.float32).tobytes()


def unpack_vector(data: bytes) -> np.ndarray:
    return np.frombuffer(data, dtype=np.float32)
