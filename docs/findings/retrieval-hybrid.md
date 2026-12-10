# Retrieval finding: hybrid search pays rent, the reranker does not

Dense retrieval alone was the quality ceiling for every variant: the first full local run recorded a hit rate at 5 of 0.564 and an MRR of 0.455. This experiment added two layers, each measurable on its own with the judge-free retrieval metrics, and holds each to the same rule as everything else in the repository: a layer stays on only if the numbers say it earned its place.

## What was added

- **Lexical retrieval.** BM25 built in process over the same chunk payloads the vector index holds, with no new dependency. It matches the literal tokens contract questions turn on (party names, section numbers, defined terms, figures), which the embedder blurs.
- **Fusion.** Dense and BM25 candidate lists, 30 each, merged by reciprocal rank fusion, which needs no score calibration between the two.
- **Reranking.** The fused pool reordered by a local cross-encoder, `BAAI/bge-reranker-base`, pinned in `configs/models.yaml` and run on CPU inside the self-hosting boundary.
- **A bench.** `make retrieval-bench` runs every non-refusal question through each mode against the gold anchors with no model answering and no judge.

## Measurement

All 1,126 chunks, 39 non-refusal questions, `BAAI/bge-small-en-v1.5` embeddings, CPU only, on a 32 GB machine under memory pressure from other workloads. Each cell is hit rate at 5 and MRR.

| Mode | Overall | Lookup (16) | Cross-reference (12) | Synthesis (11) | Seconds per query |
|---|---|---|---|---|---|
| dense | 0.564 / 0.455 | 0.688 / 0.531 | 0.250 / 0.146 | 0.727 / 0.682 | 0.03 |
| hybrid | 0.769 / 0.610 | 0.938 / 0.745 | 0.417 / 0.264 | 0.909 / 0.791 | 0.04 |
| hybrid_rerank | 0.744 / 0.584 | 0.875 / 0.740 | 0.500 / 0.204 | 0.818 / 0.773 | 31.09 |

The dense row reproduces the recorded run exactly, which validates the bench against the eval path.

## Decision

1. **Hybrid is promoted to the default.** Eight more questions find gold evidence in the top five (30 of 39 against 22), every category improves on both metrics, and the cost is a hundredth of a second per query.
2. **The reranker is rejected as a default and kept as a mode.** Against hybrid it loses one question overall, gains one in cross-reference, lowers MRR, and adds about half a minute per query on this hardware. On 39 questions a difference of one question is noise, so the honest reading is that it shows no benefit here at a large latency cost. It remains available as `RETRIEVAL_MODE=hybrid_rerank` for a rerun on faster hardware, a smaller candidate pool, or a larger question set.

## Limits

- Cross-reference retrieval is still the weak category at 0.417: one query rarely surfaces two documents. That remains the mechanical case for the agent, whose `cross_reference` tool searches per document and now uses the same hybrid pipeline.
- These are retrieval metrics only. Whether better retrieval raises judged answer quality awaits a full run and the pinned judge.
- The question set is small, and the fusion parameters were not tuned on it; they are the conventional defaults.
