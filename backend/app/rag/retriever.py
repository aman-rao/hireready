"""Semantic search over the knowledge base with cross-encoder reranking (owner: B)."""

from app.rag.chunking import skill_key
from app.encoders import embed, rerank
from app.rag.store import get_collection
from app.schemas import Chunk

CANDIDATES = 20  # retrieved before reranking down to k
FILTER_KEYS = {"kind", "skill", "interview_type", "difficulty", "source"}


def _where(filters: dict) -> dict | None:
    """Unknown keys raise, so a typo can't silently disable a filter."""
    unknown = set(filters) - FILTER_KEYS
    if unknown:
        raise ValueError(f"unknown filter keys: {sorted(unknown)}; allowed: {sorted(FILTER_KEYS)}")

    clauses = []
    for key, value in filters.items():
        if value is None:
            continue
        if key == "skill":
            key = "skill_key"
            value = [skill_key(v) for v in value] if isinstance(value, list) else skill_key(value)
        clauses.append({key: {"$in": value}} if isinstance(value, list) else {key: value})

    if not clauses:
        return None
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


def retrieve(query: str, filters: dict | None = None, k: int = 5, use_reranker: bool = True) -> list[Chunk]:
    """Top-k chunks; filters may use kind, skill, interview_type, difficulty, source (lists allowed)."""
    collection = get_collection()
    result = collection.query(
        query_embeddings=embed([query]),
        n_results=max(k, CANDIDATES) if use_reranker else k,
        where=_where(filters or {}),
        include=["documents", "metadatas", "distances"],
    )
    ids = result["ids"][0]
    if not ids:
        return []
    docs = result["documents"][0]
    metas = result["metadatas"][0]

    if use_reranker:
        scores = rerank(query, docs)
    else:
        scores = [1.0 - d for d in result["distances"][0]]  # cosine similarity

    # Chroma returns nearest first, so position = pre-rerank rank.
    candidates = [
        (cid, text, {**meta, "pre_rerank_rank": i + 1}, score)
        for i, (cid, text, meta, score) in enumerate(zip(ids, docs, metas, scores))
    ]
    ranked = sorted(candidates, key=lambda r: r[3], reverse=True)[:k]
    # Both ranks let the UI show how far the reranker moved each chunk.
    return [
        Chunk(id=cid, text=text, source=meta.get("source", ""), metadata={**meta, "rank": r + 1}, score=score)
        for r, (cid, text, meta, score) in enumerate(ranked)
    ]
