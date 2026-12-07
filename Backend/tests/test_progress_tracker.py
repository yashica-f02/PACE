"""Unit tests for independent three-cursor ProgressTracker accounting."""

from __future__ import annotations

import pytest

from pacewrite_backend.core.progress_tracker import ProgressTracker
from pacewrite_backend.models import ProgressMode


def test_three_cursors_remain_independent() -> None:
    tracker = ProgressTracker(total_words=10)
    snap = tracker.mark_playback_started(2)

    assert snap.playback_cursor == 2
    assert snap.confirmed_cursor == 0
    assert snap.resume_cursor == 0


def test_checkpoint_overlap_repeats_phrase_without_double_counting() -> None:
    # Document: "Hi, I am writing the paragraph." -> 6 words
    # Indices:   0   1 2  3       4   5
    tracker = ProgressTracker(total_words=6)
    tracker.mark_playback_started(0)

    # User says "I am" -> span [1, 3)
    s1 = tracker.apply_checkpoint(match_start=1, match_end=3, overlap_words=None)
    assert s1.confirmed_cursor == 3
    assert s1.resume_cursor == 1  # Resumes at "I am writing..."
    assert s1.newly_confirmed_words == 3
    assert s1.mode == ProgressMode.CHECKPOINT_OVERLAP

    # Next chunk plays from resume_cursor=1 ("I am writing the")
    tracker.mark_playback_started(1)

    # User repeats "I am" again -> overlap words MUST NOT count as newly written
    s2 = tracker.apply_checkpoint(match_start=1, match_end=3, overlap_words=None)
    assert s2.confirmed_cursor == 3
    assert s2.resume_cursor == 1
    assert s2.newly_confirmed_words == 0

    # User advances to "writing the" -> span [3, 5)
    s3 = tracker.apply_checkpoint(match_start=3, match_end=5, overlap_words=2)
    assert s3.confirmed_cursor == 5
    assert s3.resume_cursor == 3
    assert s3.newly_confirmed_words == 2


def test_completed_through_mode_skips_past_matched_phrase() -> None:
    tracker = ProgressTracker(total_words=6)
    tracker.mark_playback_started(0)

    # User says "Done through writing" -> span [3, 4)
    snap = tracker.apply_completed_through(match_start=3, match_end=4)
    assert snap.confirmed_cursor == 4
    assert snap.resume_cursor == 4  # Starts strictly AFTER "writing"
    assert snap.newly_confirmed_words == 4
    assert snap.mode == ProgressMode.COMPLETED_THROUGH


def test_backward_checkpoint_keeps_confirmed_cursor_at_high_water_mark() -> None:
    tracker = ProgressTracker(total_words=10)
    tracker.apply_completed_through(match_start=4, match_end=6)
    assert tracker.confirmed_cursor == 6

    # User repeats an earlier phrase [1, 3)
    snap = tracker.apply_checkpoint(match_start=1, match_end=3)
    assert snap.confirmed_cursor == 6
    assert snap.resume_cursor == 1
    assert snap.newly_confirmed_words == 0


def test_manual_next_and_repeat_from_do_not_inflate_confirmed_words() -> None:
    tracker = ProgressTracker(total_words=8)
    tracker.apply_completed_through(0, 2)
    assert tracker.confirmed_cursor == 2

    manual_snap = tracker.apply_manual_next(chunk_end_word_index=6)
    assert manual_snap.resume_cursor == 6
    assert manual_snap.confirmed_cursor == 2
    assert manual_snap.newly_confirmed_words == 0
    assert manual_snap.mode == ProgressMode.MANUAL_NEXT

    repeat_snap = tracker.apply_repeat_from(match_start=3)
    assert repeat_snap.resume_cursor == 3
    assert repeat_snap.confirmed_cursor == 2
    assert repeat_snap.newly_confirmed_words == 0


def test_invalid_span_raises_value_error() -> None:
    tracker = ProgressTracker(total_words=5)
    with pytest.raises(ValueError):
        tracker.apply_checkpoint(3, 3)
    with pytest.raises(ValueError):
        tracker.apply_completed_through(4, 2)
