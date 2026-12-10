"""The variant interface: the fixed contract between the harness and anything it scores.

A variant is anything that can answer an eval question in the answer
schema: text, citations by chunk ID, and an explicit refusal flag,
plus token usage so cost is comparable across variants. The harness
never knows what is behind the interface, which is what keeps base,
RAG, agent, and fine-tuned scores comparable.

Two built-in variants exist for the harness itself: echo, which
refuses everything and represents the floor, and oracle, which
replays the reference answer citing the gold evidence and represents
the ceiling the judge should reward. Both run without any model or
network, so the runner and later the judge are testable in CI.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from corpusgate.evals.citations import CHUNKS_PATH, load_passages

ORACLE_QUOTE_CHARS = 240


@dataclass
class Citation:
    chunk_id: str
    quote: str


@dataclass
class VariantAnswer:
    answer: str
    citations: list[Citation] = field(default_factory=list)
    refused: bool = False
    retrieved: list[str] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0


class EchoVariant:
    """Floor variant: refuses every question. No model, no retrieval."""

    name = "echo"

    def answer(self, question: dict) -> VariantAnswer:
        return VariantAnswer(
            answer="No model is behind this variant, so the question cannot be answered.",
            citations=[],
            refused=True,
        )


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.casefold()) if len(w) > 2}


def best_quote(passage: str, reference: str, limit: int = ORACLE_QUOTE_CHARS) -> tuple[int, str]:
    """The sentence of the passage sharing the most words with the reference.

    Returns the overlap count with the sentence, which is a verbatim
    span of the passage cut at a word boundary to the length limit.
    Ties go to the earlier sentence, so the choice is deterministic.
    """
    wanted = _words(reference)
    best = (-1, "")
    for sentence in re.split(r"(?<=[.;:])\s+|\n+", passage):
        sentence = sentence.strip()
        if len(sentence) > limit:
            sentence = sentence[:limit].rsplit(" ", 1)[0]
        if not sentence:
            continue
        overlap = len(wanted & _words(sentence))
        if overlap > best[0]:
            best = (overlap, sentence)
    return best


class OracleVariant:
    """Ceiling variant: replays the reference answer, citing the gold evidence.

    Useful for calibrating the judge: a healthy judge should score the
    oracle near the top of the scale on every non-refusal question. For
    that to hold under a judge that reads the cited passages, the
    oracle's citations must be real: for each gold anchor it cites the
    chunk of that section whose best sentence overlaps the reference
    answer most, quoting that sentence verbatim. Where the chunk store
    is absent (CI, before ingestion) or lacks the section, it cites the
    bare anchor with no quote, which the retrieval metrics still match.
    """

    name = "oracle"

    def __init__(self, chunks_path: str | Path = CHUNKS_PATH):
        self._chunks_path = chunks_path
        self._passages: dict[str, str] | None = None

    def _cite(self, anchor: str, reference: str) -> Citation:
        if self._passages is None:
            self._passages = load_passages(self._chunks_path)
        best = (-1, anchor, "")
        for chunk_id, text in self._passages.items():
            if chunk_id.startswith(f"{anchor}:"):
                overlap, quote = best_quote(text, reference)
                if overlap > best[0]:
                    best = (overlap, chunk_id, quote)
        return Citation(chunk_id=best[1], quote=best[2])

    def answer(self, question: dict) -> VariantAnswer:
        citations = [
            self._cite(anchor, question["reference_answer"])
            for anchor in question["gold_anchors"]
        ]
        return VariantAnswer(
            answer=question["reference_answer"],
            citations=citations,
            refused=question["category"] == "refusal",
            retrieved=[c.chunk_id for c in citations],
        )


def _base_variant():
    from corpusgate.evals.rag import BaseVariant

    return BaseVariant()


def _rag_variant():
    from corpusgate.evals.rag import RagVariant

    return RagVariant()


def _agent_variant():
    from corpusgate.agent.loop import AgentVariant

    return AgentVariant()


VARIANTS: dict[str, Callable[[], object]] = {
    EchoVariant.name: EchoVariant,
    OracleVariant.name: OracleVariant,
    "base": _base_variant,
    "rag": _rag_variant,
    "agent": _agent_variant,
}


def get_variant(name: str):
    """Instantiate a registered variant; unknown names fail with the roster."""
    if name not in VARIANTS:
        known = ", ".join(sorted(VARIANTS))
        raise KeyError(f"unknown variant {name!r}; registered variants: {known}")
    return VARIANTS[name]()
