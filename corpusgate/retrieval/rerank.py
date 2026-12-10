"""Reranking: a cross-encoder reads the question and each candidate together.

First-stage retrieval scores the question and the chunk separately;
a cross-encoder attends across both, which is what separates the
governing law clause of the right contract from the same clause in
fifteen others. It is too slow to run over the corpus, so it only
reorders the fused candidate list. The model is pinned in
configs/models.yaml and runs locally on CPU, inside the self-hosting
boundary like the embedder. The fake reranker scores by shared
tokens so the pipeline is testable in CI with no model.
"""

from pathlib import Path

import yaml

from corpusgate.retrieval.embed import MODELS_CONFIG
from corpusgate.retrieval.lexical import indexed_text, tokenize


def pinned_reranker_model(config_path: str | Path = MODELS_CONFIG) -> str:
    return yaml.safe_load(Path(config_path).read_text())["models"]["reranker"]


class CrossEncoderReranker:
    """The pinned local cross-encoder; loads lazily, runs on CPU."""

    def __init__(self, model_name: str | None = None):
        from sentence_transformers import CrossEncoder

        self.model_name = model_name or pinned_reranker_model()
        self._model = CrossEncoder(self.model_name, device="cpu", max_length=512)

    def score(self, query: str, chunks: list[dict]) -> list[float]:
        if not chunks:
            return []
        pairs = [(query, indexed_text(chunk)) for chunk in chunks]
        return [float(s) for s in self._model.predict(pairs, show_progress_bar=False)]


class FakeReranker:
    """Deterministic stand-in: the count of query tokens the chunk shares."""

    model_name = "fake"

    def score(self, query: str, chunks: list[dict]) -> list[float]:
        wanted = set(tokenize(query))
        return [float(len(wanted & set(tokenize(indexed_text(chunk))))) for chunk in chunks]


def get_reranker(kind: str = "local"):
    if kind == "local":
        return CrossEncoderReranker()
    if kind == "fake":
        return FakeReranker()
    raise ValueError(f"unknown reranker kind {kind!r}")
