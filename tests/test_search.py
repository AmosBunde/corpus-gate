"""Hybrid retrieval is testable in CI: in-process index, fake embedder, fake reranker."""

import json
from pathlib import Path

import pytest

from corpusgate.evals import retrieval_bench
from corpusgate.retrieval import index
from corpusgate.retrieval.embed import FakeEmbedder
from corpusgate.retrieval.lexical import LexicalIndex, tokenize
from corpusgate.retrieval.rerank import FakeReranker, pinned_reranker_model
from corpusgate.retrieval.search import (
    Retriever,
    configured_retriever,
    load_config,
    reciprocal_rank_fusion,
)

CHUNKS = [
    {"chunk_id": "DOC-A#section-1:0", "doc_id": "DOC-A", "section": "section-1",
     "doc_title": "ALPHA SUPPLY AGREEMENT", "text": "the governing law is Illinois"},
    {"chunk_id": "DOC-A#section-2:0", "doc_id": "DOC-A", "section": "section-2",
     "doc_title": "ALPHA SUPPLY AGREEMENT", "text": "payment terms are net thirty days"},
    {"chunk_id": "DOC-B#section-1:0", "doc_id": "DOC-B", "section": "section-1",
     "doc_title": "BETA HOSTING AGREEMENT", "text": "the governing law is Nevada"},
    {"chunk_id": "DOC-B#section-7:0", "doc_id": "DOC-B", "section": "section-7",
     "doc_title": "BETA HOSTING AGREEMENT", "text": "uptime commitment of 99.9 percent"},
]


@pytest.fixture()
def client(tmp_path: Path):
    chunks_path = tmp_path / "chunks.jsonl"
    chunks_path.write_text("".join(json.dumps(c) + "\n" for c in CHUNKS))
    client = index.get_client(":memory:")
    index.load_chunks(client, FakeEmbedder(), chunks_path)
    return client


def test_tokenize_keeps_the_tokens_contracts_turn_on() -> None:
    assert tokenize("Section 7.2: $150,000 (the “Fee”)") == ["section", "7", "2", "150", "000",
                                                              "the", "fee"]


def test_bm25_ranks_the_literal_match_first_and_filters_by_document() -> None:
    lexical = LexicalIndex(CHUNKS)
    hits = lexical.search("which law governs the hosting agreement, Nevada?", k=4)
    assert hits[0]["chunk_id"] == "DOC-B#section-1:0"
    assert hits[0]["score"] > hits[1]["score"]
    only_a = lexical.search("governing law", k=4, doc_id="DOC-A")
    assert only_a and {h["doc_id"] for h in only_a} == {"DOC-A"}
    assert lexical.search("zebra", k=4) == []


def test_rrf_rewards_agreement_between_rankings() -> None:
    a, b, c = ({"chunk_id": x} for x in "abc")
    fused = reciprocal_rank_fusion([[a, b], [c, b]], rrf_k=60)
    assert fused[0]["chunk_id"] == "b", "second in both lists beats first in one"
    assert [h["chunk_id"] for h in fused[1:]] == ["a", "c"]


def test_hybrid_finds_what_the_fake_dense_stage_cannot(client) -> None:
    # The fake embedder ranks at random, so only the lexical list knows this
    # chunk; a chunk first in one list and present in the other wins the fusion.
    hybrid = Retriever(client, FakeEmbedder(), mode="hybrid").search("uptime commitment", k=4)
    assert hybrid[0]["chunk_id"] == "DOC-B#section-7:0"
    assert {"chunk_id", "doc_id", "section", "text", "score"} <= set(hybrid[0])


def test_reranker_reorders_the_fused_pool(client) -> None:
    retriever = Retriever(client, FakeEmbedder(), mode="hybrid_rerank", reranker=FakeReranker())
    hits = retriever.search("governing law of the beta hosting agreement", k=2)
    assert hits[0]["chunk_id"] == "DOC-B#section-1:0"
    assert hits[0]["score"] >= hits[1]["score"]


def test_document_filter_holds_in_every_mode(client) -> None:
    for mode in ("dense", "hybrid", "hybrid_rerank"):
        retriever = Retriever(client, FakeEmbedder(), mode=mode, reranker=FakeReranker())
        hits = retriever.search("governing law", k=3, doc_id="DOC-A")
        assert hits and {h["doc_id"] for h in hits} == {"DOC-A"}, mode


def test_lexical_index_rebuilds_when_the_collection_grows(client, tmp_path: Path) -> None:
    retriever = Retriever(client, FakeEmbedder(), mode="hybrid")
    assert "DOC-C#section-1:0" not in [h["chunk_id"] for h in retriever.search("escrow", k=5)]
    extra = tmp_path / "extra.jsonl"
    extra.write_text(json.dumps({"chunk_id": "DOC-C#section-1:0", "doc_id": "DOC-C",
                                 "section": "section-1", "text": "escrow release terms"}) + "\n")
    index.load_chunks(client, FakeEmbedder(), extra)
    assert retriever.search("escrow", k=5)[0]["chunk_id"] == "DOC-C#section-1:0"


def test_unknown_mode_is_refused(client) -> None:
    with pytest.raises(ValueError, match="unknown retrieval mode"):
        Retriever(client, FakeEmbedder(), mode="psychic")


def test_config_pins_the_pipeline(client, monkeypatch) -> None:
    config = load_config()
    assert config["mode"] in ("dense", "hybrid", "hybrid_rerank")
    assert pinned_reranker_model() == "BAAI/bge-reranker-base"
    monkeypatch.setenv("RETRIEVAL_MODE", "dense")
    assert configured_retriever(client, FakeEmbedder()).mode == "dense"
    assert configured_retriever(client, FakeEmbedder(), mode="hybrid").mode == "hybrid"


def test_bench_scores_modes_against_gold_anchors(client) -> None:
    questions = [
        {"category": "lookup", "question": "uptime commitment",
         "gold_anchors": ["DOC-B#section-7"]},
        {"category": "lookup", "question": "zebra crossing rules",
         "gold_anchors": ["DOC-A#section-2"]},
    ]
    result = retrieval_bench.bench_mode(
        Retriever(client, FakeEmbedder(), mode="hybrid"), questions, hit_at=1
    )
    assert result["overall"]["n"] == 2 and result["lookup"]["n"] == 2
    assert result["overall"]["hit_rate"] >= 0.5
    table = retrieval_bench.render({"hybrid": result}, hit_at=1)
    assert "| hybrid |" in table and "hit@1" in table
