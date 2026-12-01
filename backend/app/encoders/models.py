"""Shared encoder models (spec 7.2, owner: A).

One SentenceTransformer (bi-encoder, for embeddings) and one CrossEncoder (for
reranking) per process, loaded on first use and shared by retrieval, ingestion
and the FNN. Call warm_up() at app startup so the first request doesn't pay
the loading cost.

Model names come from EMBEDDING_MODEL and RERANKER_MODEL in .env, with the
spec's models as defaults. The Chroma index must be built with the same
embedding model: after changing it, re-run scripts/ingest.py.
"""

import logging
import os
import threading
import time

log = logging.getLogger(__name__)

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL") or "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL = os.getenv("RERANKER_MODEL") or "cross-encoder/ms-marco-MiniLM-L-6-v2"

_lock = threading.Lock()
_embedder = None
_reranker = None


def get_embedder():
    """The shared SentenceTransformer, loaded on first call. Safe to call from several threads."""
    global _embedder
    if _embedder is None:
        with _lock:
            if _embedder is None:  # another thread may have loaded it while we waited
                from sentence_transformers import SentenceTransformer

                _embedder = _timed_load(SentenceTransformer, EMBEDDING_MODEL)
    return _embedder


def get_reranker():
    """The shared CrossEncoder, loaded on first call. Safe to call from several threads."""
    global _reranker
    if _reranker is None:
        with _lock:
            if _reranker is None:
                from sentence_transformers import CrossEncoder

                _reranker = _timed_load(CrossEncoder, RERANKER_MODEL)
    return _reranker


def embedding_dimension() -> int:
    """Length of the vectors the embedding model produces (384 for MiniLM)."""
    return get_embedder().get_embedding_dimension()


def warm_up() -> dict:
    """Load both models and run one tiny inference each, so later calls are fast.

    Call from the FastAPI startup hook. Returns the loaded models' details for logging.
    """
    start = time.perf_counter()
    embedder, reranker = get_embedder(), get_reranker()
    # The first inference initialises tokenizer and backend state; do it now, not on a user request.
    embedder.encode(["warm up"], show_progress_bar=False)
    reranker.predict([("warm up", "warm up")], show_progress_bar=False)
    info = {
        "embedding_model": EMBEDDING_MODEL,
        "embedding_dim": embedder.get_embedding_dimension(),
        "reranker_model": RERANKER_MODEL,
        "seconds": round(time.perf_counter() - start, 2),
    }
    log.info("encoders ready: %s", info)
    return info


def _timed_load(cls, name: str):
    start = time.perf_counter()
    model = cls(name)
    log.info("loaded %s %s in %.1fs", cls.__name__, name, time.perf_counter() - start)
    return model


def _reset() -> None:
    """Forget the loaded models. For tests only."""
    global _embedder, _reranker
    with _lock:
        _embedder = _reranker = None
