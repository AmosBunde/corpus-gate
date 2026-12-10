"""The retrieval pipeline: dense and lexical candidates, fused, then reranked.

Three modes, each a strict extension of the one before, so every
stage can be measured on its own with the judge-free retrieval
metrics:

- dense: the vector index alone, the M2 baseline.
- hybrid: dense and BM25 candidate lists merged by reciprocal rank
  fusion, which needs no score calibration between the two.
- hybrid_rerank: the fused candidates reordered by the pinned
  cross-encoder.

The mode and its parameters live in configs/retrieval.yaml; the
RETRIEVAL_MODE environment variable overrides the mode for
experiments. Every result is a chunk payload with its chunk ID, so
citations stay structural whatever the mode.
"""

import os
from pathlib import Path

import yaml

from corpusgate.retrieval import index
from corpusgate.retrieval.lexical import LexicalIndex

CONFIG_PATH = "configs/retrieval.yaml"
MODES = ("dense", "hybrid", "hybrid_rerank")


def reciprocal_rank_fusion(rankings: list[list[dict]], rrf_k: int = 60) -> list[dict]:
    """Merge ranked lists by summed 1 / (rrf_k + rank); ties keep first-seen order."""
    scores: dict[str, float] = {}
    payloads: dict[str, dict] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            chunk_id = hit["chunk_id"]
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (rrf_k + rank)
            payloads.setdefault(chunk_id, hit)
    ordered = sorted(scores, key=lambda chunk_id: -scores[chunk_id])
    return [{**payloads[chunk_id], "score": scores[chunk_id]} for chunk_id in ordered]


class Retriever:
    def __init__(
        self,
        client,
        embedder,
        mode: str = "dense",
        reranker=None,
        candidates: int = 30,
        rrf_k: int = 60,
    ):
        if mode not in MODES:
            raise ValueError(f"unknown retrieval mode {mode!r}; known modes: {', '.join(MODES)}")
        self._client = client
        self._embedder = embedder
        self.mode = mode
        self._reranker = reranker
        self._candidates = candidates
        self._rrf_k = rrf_k
        self._lexical: LexicalIndex | None = None
        self._lexical_count = -1

    def _dense(self, query: str, limit: int, doc_id: str | None) -> list[dict]:
        from qdrant_client import models

        query_filter = None
        if doc_id is not None:
            query_filter = models.Filter(
                must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))]
            )
        vector = self._embedder.embed([query])[0]
        hits = self._client.query_points(
            index.COLLECTION, query=vector, limit=limit, with_payload=True,
            query_filter=query_filter,
        ).points
        return [{**hit.payload, "score": float(hit.score)} for hit in hits]

    def _lexical_index(self) -> LexicalIndex:
        """BM25 over the collection's own payloads, rebuilt when the point count moves."""
        count = self._client.count(index.COLLECTION).count
        if self._lexical is None or count != self._lexical_count:
            chunks, offset = [], None
            while True:
                points, offset = self._client.scroll(
                    index.COLLECTION, limit=512, offset=offset, with_payload=True
                )
                chunks.extend(point.payload for point in points)
                if offset is None:
                    break
            chunks.sort(key=lambda chunk: chunk["chunk_id"])
            self._lexical = LexicalIndex(chunks)
            self._lexical_count = count
        return self._lexical

    def search(self, query: str, k: int = 5, doc_id: str | None = None) -> list[dict]:
        """Top-k chunk payloads for the query; doc_id restricts to one document."""
        if self.mode == "dense":
            return self._dense(query, k, doc_id)
        fused = reciprocal_rank_fusion(
            [
                self._dense(query, self._candidates, doc_id),
                self._lexical_index().search(query, self._candidates, doc_id),
            ],
            self._rrf_k,
        )
        if self.mode == "hybrid":
            return fused[:k]
        pool = fused[: self._candidates]
        scores = self._reranker_instance().score(query, pool)
        order = sorted(range(len(pool)), key=lambda i: -scores[i])
        return [{**pool[i], "score": scores[i]} for i in order[:k]]

    def _reranker_instance(self):
        if self._reranker is None:
            from corpusgate.retrieval.rerank import get_reranker

            self._reranker = get_reranker("local")
        return self._reranker


def load_config(path: str | Path = CONFIG_PATH) -> dict:
    return yaml.safe_load(Path(path).read_text())["retrieval"]


def configured_retriever(
    client, embedder, mode: str | None = None, config_path: str | Path = CONFIG_PATH
) -> Retriever:
    """The retriever the deployment runs: configs/retrieval.yaml, mode overridable."""
    config = load_config(config_path)
    return Retriever(
        client,
        embedder,
        mode=mode or os.environ.get("RETRIEVAL_MODE") or config["mode"],
        candidates=config["candidates"],
        rrf_k=config["rrf_k"],
    )
