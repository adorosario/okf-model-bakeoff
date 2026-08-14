"""Word-boundary scoring matches: critic correctly flagged the old substring
match as gameable ("RAG" in "Bragging" → match)."""
from __future__ import annotations

import pytest

from customgpt_indexer.bench.scorers.deterministic import (
    _entity_match,
    _list_match_ratio,
    _word_match,
)

# ---------- _word_match ----------


def test_word_match_whole_word_matches() -> None:
    assert _word_match("RAG vs fine-tuning", "RAG")


def test_word_match_substring_inside_word_does_not_match() -> None:
    assert not _word_match("Bragging rights", "RAG")
    assert not _word_match("Football team", "foo")


def test_word_match_case_insensitive() -> None:
    assert _word_match("Retrieval-Augmented Generation", "retrieval-augmented generation")


def test_word_match_empty_inputs() -> None:
    assert not _word_match("", "RAG")
    assert not _word_match("RAG", "")


# Tech tokens with non-word boundary chars — regression flagged by critic + reviewer.
# Previous \b-only implementation silently dropped these.
@pytest.mark.parametrize("text,gold", [
    ("We use C++ for performance", "C++"),
    ("Built in C# on .NET 8", "C#"),
    ("Built in C# on .NET 8", ".NET"),
    ("Mention @username here", "@username"),
    ("This is #typescript content", "#typescript"),
    ("Node.js 20 is required", "Node.js"),
])
def test_word_match_tech_tokens(text: str, gold: str) -> None:
    assert _word_match(text, gold), f"{gold!r} should match in {text!r}"


@pytest.mark.parametrize("text,gold", [
    # Token surrounded by punctuation — must still NOT match adjacent words.
    ("BC++D ahead", "C++"),         # not whole token
    ("C++is here", "C++"),          # rejected: trailing 'is' is word-adjacent
])
def test_word_match_tech_tokens_negative(text: str, gold: str) -> None:
    assert not _word_match(text, gold), f"{gold!r} should NOT match {text!r}"


# ---------- _list_match_ratio ----------


def test_list_match_ratio_exact() -> None:
    obs = ["RAG", "fine-tuning"]
    gold = ["RAG"]
    assert _list_match_ratio(obs, gold) == 1.0


def test_list_match_ratio_no_substring_creep() -> None:
    obs = ["Bragging", "Football"]
    gold = ["RAG", "foot"]
    # Neither RAG nor foot appears as a whole word
    assert _list_match_ratio(obs, gold) == 0.0


def test_list_match_ratio_partial() -> None:
    obs = ["RAG vs fine-tuning", "AI Safety"]
    gold = ["RAG", "Pinecone"]  # one match
    assert _list_match_ratio(obs, gold) == 0.5


def test_list_match_ratio_empty_gold() -> None:
    assert _list_match_ratio(["x"], []) == 1.0


# ---------- _entity_match ----------


def test_entity_match_full_name() -> None:
    obs = [{"name": "Alden Do Rosario"}]
    assert _entity_match(obs, "Alden Do Rosario")


def test_entity_match_long_token_present() -> None:
    """Gold 'Maria Delgado Castillo' should match observed 'Maria' since
    longest gold token (Delgado) AND first token (Maria) are checked."""
    obs = [{"name": "Maria"}]
    assert _entity_match(obs, "Maria Delgado Castillo")


def test_entity_match_rejects_substring_only() -> None:
    """'Acme' should NOT match 'Acmelabs' (substring not a whole word)."""
    obs = [{"name": "Acmelabs"}]
    assert not _entity_match(obs, "Acme")


def test_entity_match_empty_observed() -> None:
    assert not _entity_match([], "Anyone")
