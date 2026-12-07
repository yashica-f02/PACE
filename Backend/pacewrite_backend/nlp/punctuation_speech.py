"""Convert punctuation & symbols in text into spoken words while keeping original character spans."""

from __future__ import annotations

from dataclasses import dataclass

_SINGLE_CHAR_SYMBOLS: dict[str, str] = {
    ",": "comma",
    ".": "full stop",
    "?": "question mark",
    "!": "exclamation mark",
    ":": "colon",
    ";": "semicolon",
    "-": "dash",
    "–": "dash",
    "—": "dash",
    "/": "slash",
    "\\": "backslash",
    "(": "open parenthesis",
    ")": "close parenthesis",
    "[": "open bracket",
    "]": "close bracket",
    "{": "open brace",
    "}": "close brace",
    '"': "quote",
    "“": "quote",
    "”": "quote",
    "'": "quote",
    "’": "quote",
    "‘": "quote",
    "&": "ampersand",
    "@": "at sign",
    "%": "percent",
    "#": "hash",
    "$": "dollar",
    "+": "plus",
    "=": "equals",
    "*": "asterisk",
    "_": "underscore",
    "<": "less than",
    ">": "greater than",
    "|": "pipe",
    "~": "tilde",
    "^": "caret",
    "`": "backtick",
}


@dataclass(frozen=True)
class _SpanMapping:
    spoken_start: int
    spoken_end: int
    orig_start: int
    orig_end: int


@dataclass(frozen=True)
class SpokenTextPlan:
    """Spoken text along with mapping back to original character offsets."""

    spoken_text: str
    mappings: tuple[_SpanMapping, ...]

    def map_spoken_span(self, offset: int, length: int) -> tuple[int, int]:
        """Map a (offset, length) span in spoken_text back to (orig_offset, orig_length)."""
        if not self.mappings or length <= 0:
            return max(0, offset), max(0, length)
        s_start = max(0, offset)
        s_end = s_start + length
        overlapping = [
            m for m in self.mappings if m.spoken_end > s_start and m.spoken_start < s_end
        ]
        if not overlapping:
            # Fallback to nearest preceding mapping so highlight stays inside source chunk.
            preceding = [m for m in self.mappings if m.spoken_start <= s_start]
            ref = preceding[-1] if preceding else self.mappings[0]
            return ref.orig_start, max(1, ref.orig_end - ref.orig_start)
        orig_start = min(m.orig_start for m in overlapping)
        orig_end = max(m.orig_end for m in overlapping)
        return orig_start, max(1, orig_end - orig_start)


def expand_punctuation_for_speech(text: str) -> SpokenTextPlan:
    """Expand punctuation/symbols into spoken words with character alignment mapping."""
    if not text:
        return SpokenTextPlan(spoken_text="", mappings=())

    parts: list[str] = []
    mappings: list[_SpanMapping] = []
    spoken_len = 0
    n = len(text)
    i = 0

    def append_piece(piece: str, orig_start: int, orig_end: int, record_map: bool) -> None:
        nonlocal spoken_len
        if not piece:
            return
        start = spoken_len
        parts.append(piece)
        spoken_len += len(piece)
        if record_map:
            mappings.append(_SpanMapping(start, spoken_len, orig_start, orig_end))

    def ensure_space() -> None:
        if spoken_len > 0 and not parts[-1].endswith((" ", "\n", "\t")):
            append_piece(" ", 0, 0, False)

    while i < n:
        ch = text[i]

        # Preserve runs of whitespace collapsed to a single space
        if ch.isspace():
            while i < n and text[i].isspace():
                i += 1
            ensure_space()
            continue

        # Multi-character ellipsis "..." or Unicode ellipsis
        if text.startswith("...", i):
            ensure_space()
            append_piece("ellipsis", i, i + 3, True)
            i += 3
            if i < n and not text[i].isspace():
                ensure_space()
            continue
        if ch == "…":
            ensure_space()
            append_piece("ellipsis", i, i + 1, True)
            i += 1
            if i < n and not text[i].isspace():
                ensure_space()
            continue

        # Contraction/possessive apostrophe between letters (e.g. don't, Alice's) stays inline
        if (
            ch in ("'", "’")
            and i > 0
            and i + 1 < n
            and text[i - 1].isalpha()
            and text[i + 1].isalpha()
        ):
            # Merge into preceding/current word segment if needed
            append_piece(ch, i, i + 1, True)
            i += 1
            continue

        # Decimal point between digits (e.g. 3.14 -> 3 point 14)
        if (
            ch == "."
            and i > 0
            and i + 1 < n
            and text[i - 1].isdigit()
            and text[i + 1].isdigit()
        ):
            ensure_space()
            append_piece("point", i, i + 1, True)
            ensure_space()
            i += 1
            continue

        # Regular alphanumeric token run
        if ch.isalnum():
            start_i = i
            while i < n:
                cur = text[i]
                if cur.isalnum():
                    i += 1
                elif (
                    cur in ("'", "’")
                    and i > start_i
                    and i + 1 < n
                    and text[i - 1].isalpha()
                    and text[i + 1].isalpha()
                ):
                    i += 1
                else:
                    break
            append_piece(text[start_i:i], start_i, i, True)
            continue

        # Known punctuation / symbol -> spoken name
        spoken_name = _SINGLE_CHAR_SYMBOLS.get(ch)
        if spoken_name is not None:
            ensure_space()
            append_piece(spoken_name, i, i + 1, True)
            i += 1
            if i < n and not text[i].isspace():
                ensure_space()
            continue

        # Any other unknown non-space character: pass through safely
        append_piece(ch, i, i + 1, True)
        i += 1

    spoken_text = "".join(parts).strip()
    return SpokenTextPlan(spoken_text=spoken_text, mappings=tuple(mappings))
