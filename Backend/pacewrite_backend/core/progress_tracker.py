"""Independent three-cursor progress tracking for PaceWrite."""

from __future__ import annotations

from pacewrite_backend.models import CursorSnapshot, ProgressMode


class ProgressTracker:
    """Maintains independent playback, confirmed, and resume word cursors."""

    def __init__(self, total_words: int = 0) -> None:
        if total_words < 0:
            raise ValueError("total_words must be >= 0")
        self._total_words = total_words
        self._playback_cursor = 0
        self._confirmed_cursor = 0
        self._resume_cursor = 0

    @property
    def total_words(self) -> int:
        """Total number of word tokens in the active document."""
        return self._total_words

    @property
    def playback_cursor(self) -> int:
        """Word index where the currently or most recently spoken chunk began."""
        return self._playback_cursor

    @property
    def confirmed_cursor(self) -> int:
        """Highest reliably confirmed word index (exclusive count of confirmed words)."""
        return self._confirmed_cursor

    @property
    def resume_cursor(self) -> int:
        """Word index from which the next TTS chunk will be generated."""
        return self._resume_cursor

    def reset(self, total_words: int) -> CursorSnapshot:
        """Reset all three cursors for a new document."""
        if total_words < 0:
            raise ValueError("total_words must be >= 0")
        self._total_words = total_words
        self._playback_cursor = 0
        self._confirmed_cursor = 0
        self._resume_cursor = 0
        return self.snapshot()

    def snapshot(
        self,
        newly_confirmed_words: int = 0,
        mode: ProgressMode | None = None,
    ) -> CursorSnapshot:
        """Return an immutable snapshot of all three cursors."""
        return CursorSnapshot(
            playback_cursor=self._playback_cursor,
            confirmed_cursor=self._confirmed_cursor,
            resume_cursor=self._resume_cursor,
            total_words=self._total_words,
            newly_confirmed_words=newly_confirmed_words,
            mode=mode,
        )

    def mark_playback_started(self, start_word_index: int) -> CursorSnapshot:
        """Record the start word index of a spoken chunk without altering confirmation."""
        clamped = self._clamp_index(start_word_index)
        self._playback_cursor = clamped
        return self.snapshot()

    def apply_checkpoint(
        self,
        match_start: int,
        match_end: int,
        overlap_words: int | None = None,
    ) -> CursorSnapshot:
        """Confirm progress through match_end and resume with overlap at the matched phrase.

        Repeated overlap words already <= confirmed_cursor are never double-counted.
        """
        start_idx, end_idx = self._validate_span(match_start, match_end)

        previous_confirmed = self._confirmed_cursor
        if end_idx > previous_confirmed:
            self._confirmed_cursor = end_idx
            newly_confirmed = end_idx - previous_confirmed
        else:
            newly_confirmed = 0

        if overlap_words is None:
            self._resume_cursor = start_idx
        else:
            if overlap_words < 0:
                raise ValueError("overlap_words must be >= 0 or None")
            self._resume_cursor = max(start_idx, end_idx - overlap_words)

        return self.snapshot(
            newly_confirmed_words=newly_confirmed,
            mode=ProgressMode.CHECKPOINT_OVERLAP,
        )

    def apply_completed_through(self, match_start: int, match_end: int) -> CursorSnapshot:
        """Confirm progress through match_end and resume strictly after the matched phrase."""
        _, end_idx = self._validate_span(match_start, match_end)

        previous_confirmed = self._confirmed_cursor
        if end_idx > previous_confirmed:
            self._confirmed_cursor = end_idx
            newly_confirmed = end_idx - previous_confirmed
        else:
            newly_confirmed = 0

        self._resume_cursor = end_idx
        return self.snapshot(
            newly_confirmed_words=newly_confirmed,
            mode=ProgressMode.COMPLETED_THROUGH,
        )

    def apply_repeat_from(self, match_start: int) -> CursorSnapshot:
        """Move resume_cursor to match_start without advancing confirmed_cursor."""
        self._resume_cursor = self._clamp_index(match_start)
        return self.snapshot(newly_confirmed_words=0)

    def apply_manual_next(self, chunk_end_word_index: int) -> CursorSnapshot:
        """Advance resume_cursor to chunk_end_word_index without altering confirmed_cursor."""
        self._resume_cursor = self._clamp_index(chunk_end_word_index)
        return self.snapshot(newly_confirmed_words=0, mode=ProgressMode.MANUAL_NEXT)

    def is_completed(self) -> bool:
        """Return True when no unread words remain."""
        if self._total_words == 0:
            return True
        return self._resume_cursor >= self._total_words

    def _clamp_index(self, index: int) -> int:
        return max(0, min(index, self._total_words))

    def _validate_span(self, match_start: int, match_end: int) -> tuple[int, int]:
        start_idx = self._clamp_index(match_start)
        end_idx = self._clamp_index(match_end)
        if end_idx <= start_idx:
            raise ValueError(
                f"Invalid matched span [{match_start}, {match_end}) for total_words={self._total_words}"
            )
        return start_idx, end_idx
