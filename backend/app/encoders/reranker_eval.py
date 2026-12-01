"""Evaluating the cross-encoder reranker (spec 7.2, owner: A).

Compares retrieval with and without reranking on hand-labelled queries
(backend/data/eval/reranker_queries.jsonl). Each query lists the KB chunk IDs
judged relevant, out of a pool formed from both systems' top 10 results, so
every result in either system's top 5 has a judgement.

Metrics, at k = 5 (the agent shows the top few retrieved questions):
- hit@k: share of queries with at least one relevant result in the top k (spec 7.2)
- MRR@k: mean of 1 / rank of the first relevant result (0 if none in the top k)
- precision@k: share of the top k results that are relevant
"""

import json
import time
from dataclasses import dataclass
from pathlib import Path

from app.rag.retriever import retrieve

QUERIES_PATH = Path(__file__).resolve().parents[2] / "data" / "eval" / "reranker_queries.jsonl"
K = 5


@dataclass
class QueryResult:
    query_id: str
    query_type: str
    ranked_ids: list[str]  # top-k chunk IDs, best first
    relevant: set[str]
    seconds: float

    def hit(self) -> float:
        return float(any(i in self.relevant for i in self.ranked_ids))

    def reciprocal_rank(self) -> float:
        for rank, chunk_id in enumerate(self.ranked_ids, start=1):
            if chunk_id in self.relevant:
                return 1.0 / rank
        return 0.0

    def precision(self) -> float:
        return sum(i in self.relevant for i in self.ranked_ids) / len(self.ranked_ids) if self.ranked_ids else 0.0

    def unjudged(self, judged: set[str]) -> list[str]:
        return [i for i in self.ranked_ids if i not in judged]


def load_queries(path: Path = QUERIES_PATH) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def run(queries: list[dict], use_reranker: bool, k: int = K) -> list[QueryResult]:
    """Retrieve the top k for every query, timing each call."""
    results = []
    for q in queries:
        start = time.perf_counter()
        chunks = retrieve(q["query"], q["filters"], k=k, use_reranker=use_reranker)
        seconds = time.perf_counter() - start
        results.append(QueryResult(q["id"], q["type"], [c.id for c in chunks], set(q["relevant"]), seconds))
    return results


def summarize(results: list[QueryResult]) -> dict:
    """Mean metrics over a list of query results."""
    n = len(results)
    return {
        "queries": n,
        "hit@5": sum(r.hit() for r in results) / n,
        "mrr@5": sum(r.reciprocal_rank() for r in results) / n,
        "precision@5": sum(r.precision() for r in results) / n,
        "ms_per_query": 1000 * sum(r.seconds for r in results) / n,
    }


def compare(queries: list[dict], k: int = K) -> dict[str, list[QueryResult]]:
    """Results without and with the reranker.

    Raises ValueError if a top-k result has no relevance judgement, which means
    the labels were made on a different index and need re-pooling.
    """
    # Warm up both paths (index, models, caches) so neither mode's timing pays for first use.
    run(queries[:3], use_reranker=False, k=k)
    run(queries[:3], use_reranker=True, k=k)
    out = {"without reranker": run(queries, use_reranker=False, k=k), "with reranker": run(queries, use_reranker=True, k=k)}
    judged = {q["id"]: set(q["judged"]) for q in queries}
    missing = {r.query_id: r.unjudged(judged[r.query_id]) for rs in out.values() for r in rs if r.unjudged(judged[r.query_id])}
    if missing:
        raise ValueError(f"results without a relevance judgement (re-pool and label them): {missing}")
    return out
