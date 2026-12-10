"""Citation evidence: verbatim quote checks and passage lookup by chunk ID.

A citation is a chunk ID plus a quote. Restricting the ID to chunks
the model actually saw is half of structural honesty; the other half
is that the quote appears in the chunk it names. Both checks are
mechanical, so they run before any judge sees an answer, and the
judge then receives the cited passages themselves rather than bare
identifiers.
"""

import json
import re
import unicodedata
from pathlib import Path

CHUNKS_PATH = "corpus/normalized/chunks.jsonl"

# Single, double, curly, and backtick marks all fold to one character: a model
# answering in JSON routinely swaps double quotes in the source for single ones.
_QUOTE_MARKS = str.maketrans(dict.fromkeys("‘’“”\"`", "'"))
_ELLIPSIS = re.compile(r"\.{3,}|…")


def _canonical(text: str) -> str:
    """Fold the differences that are typography, not content."""
    text = unicodedata.normalize("NFKC", text).translate(_QUOTE_MARKS)
    return " ".join(text.split()).casefold()


def quote_supported(quote: str, passage: str) -> bool:
    """True when the quote appears verbatim in the passage.

    Whitespace, case, and the style of quote marks (single, double,
    curly) are ignored. An ellipsis splits the quote into fragments that must all
    appear, in order. An empty quote supports nothing.
    """
    haystack = _canonical(passage)
    fragments = [f.strip(" \"'") for f in _ELLIPSIS.split(_canonical(quote))]
    fragments = [f for f in fragments if f]
    if not fragments:
        return False
    position = 0
    for fragment in fragments:
        found = haystack.find(fragment, position)
        if found < 0:
            return False
        position = found + len(fragment)
    return True


def load_passages(chunks_path: str | Path = CHUNKS_PATH) -> dict[str, str]:
    """Chunk ID to text for the whole chunk store; empty when the store is absent."""
    path = Path(chunks_path)
    if not path.exists():
        return {}
    passages = {}
    for line in path.read_text().splitlines():
        chunk = json.loads(line)
        passages[chunk["chunk_id"]] = chunk["text"]
    return passages


def resolve_passage(chunk_id: str, passages: dict[str, str]) -> str | None:
    """The text a citation points at, or None when no such chunk exists.

    A full chunk ID resolves to its chunk. A bare anchor (DOCID#slug,
    the form the oracle variant cites) resolves to every chunk of that
    section joined in order, so the ceiling variant stays judgeable.
    """
    if chunk_id in passages:
        return passages[chunk_id]
    section = [text for cid, text in passages.items() if cid.startswith(f"{chunk_id}:")]
    return "\n".join(section) if section and chunk_id else None
