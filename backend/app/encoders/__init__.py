"""Encoder models: embeddings and reranking (owner: A)."""

from pathlib import Path

from dotenv import load_dotenv

# Load the repo-root .env before models.py reads EMBEDDING_MODEL / RERANKER_MODEL
# (same approach as app/rag/__init__.py).
load_dotenv(Path(__file__).resolve().parents[3] / ".env")

from app.encoders.embed import embed, embed_document, embed_documents, pooling_description  # noqa: E402
from app.encoders.models import (  # noqa: E402
    EMBEDDING_MODEL,
    RERANKER_MODEL,
    embedding_dimension,
    get_embedder,
    get_reranker,
    warm_up,
)
from app.encoders.rerank import rerank  # noqa: E402

__all__ = [
    "EMBEDDING_MODEL",
    "RERANKER_MODEL",
    "embed",
    "embed_document",
    "embed_documents",
    "embedding_dimension",
    "get_embedder",
    "get_reranker",
    "pooling_description",
    "rerank",
    "warm_up",
]
