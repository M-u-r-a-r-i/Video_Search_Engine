"""Lazy search models shared by indexing and retrieval."""

import threading
import numpy as np

from videorag.config import EMBED_MODEL_NAME, RERANKER_MODEL_NAME

_model_lock = threading.Lock()
_embed_model = None
_reranker = None

def _get_embed_model():
    global _embed_model
    with _model_lock:
        if _embed_model is None:
            from sentence_transformers import SentenceTransformer
            _embed_model = SentenceTransformer(EMBED_MODEL_NAME)
    return _embed_model


def _get_reranker():
    global _reranker
    with _model_lock:
        if _reranker is None:
            from sentence_transformers import CrossEncoder
            _reranker = CrossEncoder(RERANKER_MODEL_NAME)
    return _reranker


def _embed(texts: list[str]) -> np.ndarray:
    vecs = _get_embed_model().encode(texts, normalize_embeddings=True)
    return np.asarray(vecs, dtype=np.float32)


def _rerank(query: str, texts: list[str]) -> list[float]:
    if not texts:
        return []
    return [float(s) for s in _get_reranker().predict([[query, t] for t in texts])]

