"""Unit tests for deterministic English CommandParser (with extensible alias support)."""

from __future__ import annotations

import pytest

from pacewrite_backend.audio.command_parser import CommandParser, CommandType


@pytest.mark.parametrize(
    ("utterance", "expected"),
    [
        ("next", CommandType.NEXT),
        ("Next.", CommandType.NEXT),
        ("continue", CommandType.NEXT),
        ("hmm", CommandType.NEXT),
        ("Hmm...", CommandType.NEXT),
        ("hm", CommandType.NEXT),
        ("done", CommandType.NEXT),
        ("repeat", CommandType.REPEAT),
        ("Repeat!", CommandType.REPEAT),
        ("again", CommandType.REPEAT),
        ("pause", CommandType.PAUSE),
        ("wait", CommandType.PAUSE),
        ("hold on", CommandType.PAUSE),
        ("stop reading", CommandType.PAUSE),
        ("resume", CommandType.RESUME),
        ("start again", CommandType.RESUME),
        ("slower", CommandType.SLOWER),
        ("slow", CommandType.SLOWER),
        ("slow down", CommandType.SLOWER),
        ("faster", CommandType.FASTER),
        ("fast", CommandType.FASTER),
        ("speed up", CommandType.FASTER),
    ],
)
def test_standalone_english_commands(
    utterance: str, expected: CommandType
) -> None:
    parser = CommandParser()
    parsed = parser.parse(utterance)

    assert parsed is not None
    assert parsed.command == expected
    assert parsed.argument is None


def test_phrase_commands_extract_argument_cleanly() -> None:
    parser = CommandParser()

    r1 = parser.parse("Repeat from I am writing.")
    assert r1 is not None
    assert r1.command == CommandType.REPEAT_FROM
    assert r1.argument == "i am writing"

    d1 = parser.parse("Done through the paragraph!")
    assert d1 is not None
    assert d1.command == CommandType.DONE_THROUGH
    assert d1.argument == "the paragraph"

    d2 = parser.parse("Completed through first sentence")
    assert d2 is not None
    assert d2.command == CommandType.DONE_THROUGH
    assert d2.argument == "first sentence"


@pytest.mark.parametrize(
    "non_command",
    [
        "",
        "   ",
        "I am",
        "I am writing",
        "wait for the bus",
        "the next paragraph is long",
        "please repeat that later",
        "repeat from",
        "done through",
        "hello world",
    ],
)
def test_non_commands_and_checkpoints_are_not_classified_as_commands(
    non_command: str,
) -> None:
    parser = CommandParser()
    assert parser.parse(non_command) is None


def test_custom_aliases_remain_extensible() -> None:
    parser = CommandParser(aliases={"next": ["advance"], "pause": ["hold on"]})
    nxt = parser.parse("Advance")
    assert nxt is not None and nxt.command == CommandType.NEXT
    assert parser.parse("next") is None
