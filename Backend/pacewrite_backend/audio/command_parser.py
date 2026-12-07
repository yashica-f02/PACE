"""Deterministic English voice command parser (extensible via alias configuration)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum

from config import default_command_aliases

_EDGE_PUNCT_RE = re.compile(r"^[\s.,!?;:\"'“”‘’()\[\]।-]+|[\s.,!?;:\"'“”‘’()\[\]।-]+$")
_SPACE_RE = re.compile(r"\s+")


class CommandType(str, Enum):
    """Supported deterministic voice commands."""

    NEXT = "next"
    REPEAT = "repeat"
    PAUSE = "pause"
    RESUME = "resume"
    SLOWER = "slower"
    FASTER = "faster"
    REPEAT_FROM = "repeat_from"
    DONE_THROUGH = "done_through"


@dataclass(frozen=True)
class ParsedCommand:
    """Structured command recognized from an utterance."""

    command: CommandType
    matched_alias: str
    argument: str | None = None


_PREFIX_COMMANDS: tuple[CommandType, ...] = (
    CommandType.REPEAT_FROM,
    CommandType.DONE_THROUGH,
)

_STANDALONE_COMMANDS: tuple[CommandType, ...] = (
    CommandType.NEXT,
    CommandType.REPEAT,
    CommandType.PAUSE,
    CommandType.RESUME,
    CommandType.SLOWER,
    CommandType.FASTER,
)


def _normalize_utterance(text: str) -> str:
    """Lowercase, strip edge punctuation, and collapse whitespace."""
    collapsed = _SPACE_RE.sub(" ", text.strip()).casefold()
    return _EDGE_PUNCT_RE.sub("", collapsed).strip()


class CommandParser:
    """Deterministic rule-based parser for English voice commands (extensible via aliases)."""

    def __init__(self, aliases: dict[str, list[str]] | None = None) -> None:
        raw_aliases = aliases if aliases is not None else default_command_aliases()
        self._prefix_rules: list[tuple[CommandType, str]] = []
        self._standalone_rules: dict[str, CommandType] = {}

        for cmd_type in _PREFIX_COMMANDS:
            for alias in raw_aliases.get(cmd_type.value, []):
                norm = _normalize_utterance(alias)
                if norm:
                    self._prefix_rules.append((cmd_type, norm))

        # Sort longer prefixes first so "phir se from" matches before "phir se".
        self._prefix_rules.sort(key=lambda item: len(item[1]), reverse=True)

        for cmd_type in _STANDALONE_COMMANDS:
            for alias in raw_aliases.get(cmd_type.value, []):
                norm = _normalize_utterance(alias)
                if norm:
                    self._standalone_rules[norm] = cmd_type

    def parse(self, transcript: str) -> ParsedCommand | None:
        """Return ParsedCommand only when a clear deterministic command pattern matches.

        Phrases like "I am" or arbitrary document sentences return None so they can be
        evaluated as spoken progress checkpoints.
        """
        normalized = _normalize_utterance(transcript)
        if not normalized:
            return None

        # 1. Check explicit prefix-argument commands first (e.g., "repeat from ...", "done through ...").
        for cmd_type, prefix in self._prefix_rules:
            prefix_with_space = prefix + " "
            if normalized.startswith(prefix_with_space):
                argument = _normalize_utterance(normalized[len(prefix_with_space) :])
                if argument:
                    return ParsedCommand(
                        command=cmd_type,
                        matched_alias=prefix,
                        argument=argument,
                    )
                # Bare prefix without target phrase is not an actionable phrase command.
                return None

        # 2. Check exact standalone command aliases (no substring guessing).
        matched_standalone = self._standalone_rules.get(normalized)
        if matched_standalone is not None:
            return ParsedCommand(
                command=matched_standalone,
                matched_alias=normalized,
                argument=None,
            )

        return None
