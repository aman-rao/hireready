"""Per-process bi-encoder and cross-encoder, lazily loaded and shared (owner: A).

Changing EMBEDDING_MODEL requires re-running scripts/ingest.py.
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
    """Thread-safe."""
    global _embedder
    if _embedder is None:
        with _lock:
            if _embedder is None:  # another thread may have loaded it meanwhile
                from sentence_transformers import SentenceTransformer

                _embedder = _timed_load(SentenceTransformer, EMBEDDING_MODEL)
    return _embedder


def get_reranker():
    """Thread-safe."""
    global _reranker
    if _reranker is None:
        with _lock:
            if _reranker is None:
                from sentence_transformers import CrossEncoder

                _reranker = _timed_load(CrossEncoder, RERANKER_MODEL)
    return _reranker


def warm_up() -> dict:
    """Load both models at startup; returns model details for logging."""
    start = time.perf_counter()
    embedder, reranker = get_embedder(), get_reranker()
    # The first inference initialises backend state; pay that now, not on a request.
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
