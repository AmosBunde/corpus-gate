"""A quote counts only when it is in the passage; typography is forgiven, content is not."""

import pytest

from corpusgate.evals.citations import quote_supported, resolve_passage

PASSAGE = "This Agreement shall be governed by\nthe laws of the State of “Nevada”, U.S.A."


@pytest.mark.parametrize("quote", [
    "governed by the laws of the State",
    "GOVERNED BY   the laws",
    'State of "Nevada"',
    "State of 'Nevada'",
    "\"governed by the laws\"",
    "This Agreement ... State of",
    "This Agreement … U.S.A.",
])
def test_verbatim_quotes_pass(quote: str) -> None:
    assert quote_supported(quote, PASSAGE)


@pytest.mark.parametrize("quote", [
    "",
    "   ",
    "...",
    "governed by the laws of the State of Michigan",
    "State of ... This Agreement",
    "the agreement is governed by Nevada law",
])
def test_invented_or_reordered_quotes_fail(quote: str) -> None:
    assert not quote_supported(quote, PASSAGE)


def test_resolve_passage_exact_anchor_and_missing() -> None:
    passages = {"D#s:0": "first", "D#s:1": "second", "D#t:0": "other"}
    assert resolve_passage("D#s:1", passages) == "second"
    assert resolve_passage("D#s", passages) == "first\nsecond"
    assert resolve_passage("D#missing:0", passages) is None
    assert resolve_passage("", passages) is None
