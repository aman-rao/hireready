"""Reranking with the shared cross-encoder (spec 5 / 7.2, owner: A).

A cross-encoder reads the query and a candidate text together, which ranks
more accurately than comparing two separately computed embeddings but is too
slow to run over the whole knowledge base. The retriever therefore takes the
top 20 by embedding similarity and uses rerank() to reorder them (spec 5:
top-20 -> top-5).

rerank() makes the same call Part B's bridge made, so retrieval results and
Chunk.score values are unchanged by the switch.
"""

from app.encoders.models import get_reranker

BATCH_SIZE = 32  # sentence-transformers' default


def rerank(query: str, texts: list[str]) -> list[float]:
    """Relevance score for each (query, text) pair, in input order; higher is more relevant.

    Scores are the model's raw outputs. They are only meaningful relative to
    each other for the same query; don't compare them across queries.
    """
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
