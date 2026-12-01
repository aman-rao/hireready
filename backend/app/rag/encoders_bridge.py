"""Connects retrieval and ingestion to A's encoder models (app/encoders/).

embed() and rerank() keep the names and signatures the rest of rag/ uses; they
now call A's shared models, so retrieval, ingestion and the FNN load each
model once per process.

IMPORTANT: ingestion and querying must use the same embedding model. If the
model changes, re-run scripts/ingest.py.
"""

from app import encoders

# Re-exported for scripts/ingest.py, which reports the model it embeds with.
EMBEDDING_MODEL = encoders.EMBEDDING_MODEL
RERANKER_MODEL = encoders.RERANKER_MODEL


def embed(texts: list[str]) -> list[list[float]]:
    """A's embed() (spec 6.2). Returns unit-length vectors."""
    return encoders.embed(texts)


def rerank(query: str, texts: list[str]) -> list[float]:
    """Relevance score for each (query, text) pair; higher is more relevant."""
    return encoders.rerank(query, texts)
