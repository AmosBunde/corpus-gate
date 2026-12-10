"""Retrieval bench: hit rate and MRR per retrieval mode, with no model answering.

The retrieval metrics are mechanical, so a retrieval change can be
measured against the gold anchors without generating a single answer
or calling a judge. This runs every non-refusal question through each
mode and reports hit rate at k and MRR overall and per category,
which is the evidence a change to configs/retrieval.yaml rests on.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import yaml

from corpusgate.evals.metrics import question_metrics
from corpusgate.evals.schema import load_questions
from corpusgate.retrieval import index
from corpusgate.retrieval.search import MODES, configured_retriever


def bench_mode(retriever, questions: list[dict], hit_at: int) -> dict:
    rows = []
    started = time.perf_counter()
    for q in questions:
        retrieved = [hit["chunk_id"] for hit in retriever.search(q["question"], k=hit_at)]
        rows.append({"category": q["category"],
                     **question_metrics(retrieved, q["gold_anchors"], hit_at)})
    seconds = time.perf_counter() - started

    def aggregate(subset: list[dict]) -> dict:
        return {
            "n": len(subset),
            "hit_rate": round(sum(r["hit"] for r in subset) / len(subset), 3),
            "mrr": round(sum(r["reciprocal_rank"] for r in subset) / len(subset), 3),
        }

    result = {"overall": aggregate(rows), "seconds_per_query": round(seconds / len(rows), 2)}
    for category in sorted({r["category"] for r in rows}):
        result[category] = aggregate([r for r in rows if r["category"] == category])
    return result


def render(results: dict[str, dict], hit_at: int) -> str:
    scopes = [s for s in next(iter(results.values())) if s != "seconds_per_query"]
    header = ["mode", *(f"{s} hit@{hit_at} / MRR" for s in scopes), "s per query"]
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(" --- " for _ in header) + "|"]
    for mode, result in results.items():
        cells = [f"{result[s]['hit_rate']:.3f} / {result[s]['mrr']:.3f}" for s in scopes]
        lines.append(f"| {mode} | " + " | ".join(cells) + f" | {result['seconds_per_query']} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modes", nargs="*", default=list(MODES), choices=MODES)
    parser.add_argument("--questions", default="evalset/questions.jsonl")
    parser.add_argument("--embedder", default="local", choices=["local", "fake"])
    parser.add_argument("--load-chunks", default=None,
                        help="load this chunks file first (for QDRANT_URL=:memory:)")
    parser.add_argument("--out", default=None, help="also write the results as JSON")
    args = parser.parse_args(argv)
    from corpusgate.retrieval.embed import get_embedder

    hit_at = yaml.safe_load(Path("configs/eval.yaml").read_text())["retrieval"]["hit_at"]
    questions = [q for q in load_questions(args.questions) if q["category"] != "refusal"]
    client = index.get_client()
    embedder = get_embedder(args.embedder)
    if args.load_chunks:
        index.load_chunks(client, embedder, args.load_chunks)
    results = {
        mode: bench_mode(configured_retriever(client, embedder, mode=mode), questions, hit_at)
        for mode in args.modes
    }
    print(render(results, hit_at))
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
