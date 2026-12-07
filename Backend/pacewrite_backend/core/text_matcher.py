"""Windowed RapidFuzz checkpoint matching engine for PaceWrite."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from rapidfuzz import fuzz

from pacewrite_backend.core.chunk_generator import normalize_token
from pacewrite_backend.models import DocumentToken


class MatchStatus(str, Enum):
    """Outcome of matching recognized speech against the source document."""

    MATCHED = "MATCHED"
    AMBIGUOUS = "AMBIGUOUS"
    LOW_CONFIDENCE = "LOW_CONFIDENCE"
    EMPTY_INPUT = "EMPTY_INPUT"


@dataclass(frozen=True)
class MatchCandidate:
    """Single candidate span in the source document."""

    start_word_index: int
    end_word_index: int  # Exclusive word index
    score: float
    matched_text: str
    word_count: int
    distance_from_playback: int


@dataclass(frozen=True)
class MatchResult:
    """Structured result of checkpoint matching."""

    status: MatchStatus
    best_candidate: MatchCandidate | None
    runner_up: MatchCandidate | None
    window_start: int
    window_end: int
    message: str


def normalize_speech_words(text: str) -> list[str]:
    """Normalize a speech transcript into non-empty normalized word tokens."""
    words: list[str] = []
    for raw in text.split():
        norm = normalize_token(raw)
        if norm:
            words.append(norm)
    return words


class TextMatcher:
    """Searches a limited cursor-centered window using RapidFuzz similarity."""

    def __init__(
        self,
        match_threshold: float = 78.0,
        ambiguity_margin: float = 6.0,
        lookback_words: int = 12,
        lookahead_words: int = 1,
    ) -> None:
        self.match_threshold = match_threshold
        self.ambiguity_margin = ambiguity_margin
        self.lookback_words = lookback_words
        self.lookahead_words = lookahead_words

    def compute_search_window(
        self,
        total_words: int,
        playback_cursor: int,
        confirmed_cursor: int,
        current_chunk_length: int = 4,
    ) -> tuple[int, int]:
        """Compute bounded [window_start, window_end) word indices near active cursors."""
        if total_words <= 0:
            return 0, 0
        anchor_start = min(confirmed_cursor, playback_cursor)
        anchor_end = max(confirmed_cursor, playback_cursor + max(1, current_chunk_length))
        win_start = max(0, anchor_start - self.lookback_words)
        win_end = min(total_words, anchor_end + self.lookahead_words)
        return win_start, win_end

    def match(
        self,
        tokens: list[DocumentToken],
        source_text: str,
        recognized_text: str,
        playback_cursor: int = 0,
        confirmed_cursor: int = 0,
        current_chunk_length: int = 4,
        search_window: tuple[int, int] | None = None,
    ) -> MatchResult:
        """Match recognized speech against a bounded window of document tokens."""
        query_words = normalize_speech_words(recognized_text)
        if not query_words:
            return MatchResult(
                status=MatchStatus.EMPTY_INPUT,
                best_candidate=None,
                runner_up=None,
                window_start=0,
                window_end=0,
                message="No recognizable words detected.",
            )

        total_words = len(tokens)
        if total_words == 0:
            return MatchResult(
                status=MatchStatus.LOW_CONFIDENCE,
                best_candidate=None,
                runner_up=None,
                window_start=0,
                window_end=0,
                message="Document is empty.",
            )

        if search_window is None:
            win_start, win_end = self.compute_search_window(
                total_words=total_words,
                playback_cursor=playback_cursor,
                confirmed_cursor=confirmed_cursor,
                current_chunk_length=current_chunk_length,
            )
        else:
            win_start = max(0, min(search_window[0], total_words))
            win_end = max(win_start, min(search_window[1], total_words))

        window_norm_tokens = [
            tok for tok in tokens[win_start:win_end] if tok.normalized
        ]
        if not window_norm_tokens:
            return MatchResult(
                status=MatchStatus.LOW_CONFIDENCE,
                best_candidate=None,
                runner_up=None,
                window_start=win_start,
                window_end=win_end,
                message="No searchable tokens in active window.",
            )

        query_str = " ".join(query_words)
        m = len(query_words)
        min_len = max(1, m - 1)
        max_len = min(len(window_norm_tokens), m + (2 if m >= 3 else 1))

        candidates: list[MatchCandidate] = []
        n_win = len(window_norm_tokens)

        for start_pos in range(n_win):
            for span_len in range(min_len, max_len + 1):
                end_pos = start_pos + span_len
                if end_pos > n_win:
                    break

                span_tokens = window_norm_tokens[start_pos:end_pos]
                cand_str = " ".join(t.normalized for t in span_tokens)
                score = float(fuzz.ratio(query_str, cand_str))

                doc_start = span_tokens[0].index
                doc_end = span_tokens[-1].index + 1
                original_slice = source_text[
                    tokens[doc_start].start_char : tokens[doc_end - 1].end_char
                ]

                candidates.append(
                    MatchCandidate(
                        start_word_index=doc_start,
                        end_word_index=doc_end,
                        score=score,
                        matched_text=original_slice,
                        word_count=span_len,
                        distance_from_playback=abs(doc_start - playback_cursor),
                    )
                )

        if not candidates:
            return MatchResult(
                status=MatchStatus.LOW_CONFIDENCE,
                best_candidate=None,
                runner_up=None,
                window_start=win_start,
                window_end=win_end,
                message="No match candidates available in window.",
            )

        spoken_end = playback_cursor + max(1, current_chunk_length)

        # Rank by: inside already-spoken region first, highest similarity,
        # closest word count, and proximity to the active chunk.
        candidates.sort(
            key=lambda c: (
                0 if c.end_word_index <= spoken_end else 1,
                -round(c.score, 4),
                abs(c.word_count - m),
                c.distance_from_playback,
            )
        )

        best = candidates[0]
        runner_up = next(
            (
                c
                for c in candidates[1:]
                if c.end_word_index <= best.start_word_index
                or c.start_word_index >= best.end_word_index
            ),
            None,
        )

        # Require higher exactness for single-word checkpoints to prevent false jumps.
        effective_threshold = self.match_threshold
        if m == 1:
            effective_threshold = max(
                self.match_threshold, 88.0 if len(query_str) <= 3 else 84.0
            )

        if best.score < effective_threshold:
            return MatchResult(
                status=MatchStatus.LOW_CONFIDENCE,
                best_candidate=best,
                runner_up=runner_up,
                window_start=win_start,
                window_end=win_end,
                message=(
                    f"Low-confidence match ({best.score:.1f} < {effective_threshold:.1f}); "
                    "please repeat clearly."
                ),
            )

        if (
            runner_up is not None
            and (best.score - runner_up.score) <= self.ambiguity_margin
            and runner_up.score >= (effective_threshold - self.ambiguity_margin)
        ):
            return MatchResult(
                status=MatchStatus.AMBIGUOUS,
                best_candidate=best,
                runner_up=runner_up,
                window_start=win_start,
                window_end=win_end,
                message=(
                    "Multiple similar matches found nearby; please repeat a slightly longer phrase."
                ),
            )

        return MatchResult(
            status=MatchStatus.MATCHED,
            best_candidate=best,
            runner_up=runner_up,
            window_start=win_start,
            window_end=win_end,
            message=f"Matched '{best.matched_text}' ({best.score:.1f}%).",
        )
