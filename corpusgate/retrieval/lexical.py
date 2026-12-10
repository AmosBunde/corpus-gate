"""Lexical retrieval: BM25 over the same chunks the vector index holds.

Dense embeddings blur exactly the tokens contract questions turn on:
party names, section numbers, defined terms, dollar figures. BM25
matches those tokens literally, so it finds the chunks the embedder
ranks low. The index is built in process from chunk payloads with no
dependency beyond the standard library; at corpus sizes in the low
thousands of chunks a build takes well under a second.
"""

import math
import re
from collections import Counter

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.casefold())


class LexicalIndex:
    """Okapi BM25 with the non-negative Lucene IDF."""

    def __init__(self, chunks: list[dict], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self._k1 = k1
        self._b = b
        self._postings: dict[str, list[tuple[int, int]]] = {}
        self._lengths: list[int] = []
        for position, chunk in enumerate(chunks):
            tokens = tokenize(indexed_text(chunk))
            self._lengths.append(len(tokens))
            for term, frequency in Counter(tokens).items():
                self._postings.setdefault(term, []).append((position, frequency))
        self._mean_length = (sum(self._lengths) / len(self._lengths)) if chunks else 0.0

    def search(self, query: str, k: int, doc_id: str | None = None) -> list[dict]:
        """Top-k chunk payloads with BM25 scores; doc_id restricts to one document."""
        total = len(self.chunks)
        scores: dict[int, float] = {}
        for term in set(tokenize(query)):
            postings = self._postings.get(term)
            if not postings:
                continue
            idf = math.log(1 + (total - len(postings) + 0.5) / (len(postings) + 0.5))
            for position, frequency in postings:
                if doc_id is not None and self.chunks[position]["doc_id"] != doc_id:
                    continue
                length_norm = 1 - self._b + self._b * self._lengths[position] / self._mean_length
                gain = frequency * (self._k1 + 1) / (frequency + self._k1 * length_norm)
                scores[position] = scores.get(position, 0.0) + idf * gain
        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:k]
        return [{**self.chunks[position], "score": score} for position, score in ranked]


def indexed_text(chunk: dict) -> str:
    """What both the lexical index and the reranker read: the chunk with its document identity."""
    return f"{chunk['doc_id']} {chunk.get('doc_title', '')}\n{chunk['text']}"
