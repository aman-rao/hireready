"""Cross-encoder reranking of the retriever's top-20 candidates (owner: A)."""

from app.encoders.models import get_reranker

BATCH_SIZE = 32  # sentence-transformers' default


def rerank(query: str, texts: list[str]) -> list[float]:
    """Raw relevance scores in input order; only comparable within one query."""
    if isinstance(texts, str):
        raise TypeError("rerank() takes a list of strings; wrap a single text as [text]")
    if not texts:
        return []
    scores = get_reranker().predict(
        [(query, text) for text in texts],
        batch_size=BATCH_SIZE,
        show_progress_bar=False,
    )
    return [float(s) for s in scores]
