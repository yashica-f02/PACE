"""Unit tests for windowed RapidFuzz TextMatcher and cursor semantics."""

from __future__ import annotations

from pacewrite_backend.audio.command_parser import CommandParser, CommandType
from pacewrite_backend.core.chunk_generator import tokenize_document
from pacewrite_backend.core.progress_tracker import ProgressTracker
from pacewrite_backend.core.text_matcher import MatchStatus, TextMatcher
from pacewrite_backend.models import ProgressMode


def test_checkpoint_overlap_i_am_resumes_at_i_am_writing() -> None:
    doc = "Hi, I am writing the paragraph."
    tokens = tokenize_document(doc)
    tracker = ProgressTracker(total_words=len(tokens))
    tracker.mark_playback_started(0)

    parser = CommandParser()
    assert parser.parse("I am") is None

    matcher = TextMatcher()
    res = matcher.match(
        tokens=tokens,
        source_text=doc,
        recognized_text="I am",
        playback_cursor=tracker.playback_cursor,
        confirmed_cursor=tracker.confirmed_cursor,
        current_chunk_length=4,
    )

    assert res.status == MatchStatus.MATCHED
    assert res.best_candidate is not None
    assert res.best_candidate.start_word_index == 1
    assert res.best_candidate.end_word_index == 3
    assert res.best_candidate.matched_text == "I am"

    snap = tracker.apply_checkpoint(
        res.best_candidate.start_word_index,
        res.best_candidate.end_word_index,
    )
    assert snap.confirmed_cursor == 3
    assert snap.resume_cursor == 1  # Next reading starts: "I am writing..."
    assert snap.mode == ProgressMode.CHECKPOINT_OVERLAP
    assert doc[tokens[snap.resume_cursor].start_char :].startswith("I am writing")


def test_completed_through_mode_advances_strictly_past_matched_phrase() -> None:
    doc = "Hi, I am writing the paragraph."
    tokens = tokenize_document(doc)
    tracker = ProgressTracker(total_words=len(tokens))
    tracker.mark_playback_started(0)

    cmd = CommandParser().parse("Done through writing")
    assert cmd is not None and cmd.command == CommandType.DONE_THROUGH
    assert cmd.argument == "writing"

    matcher = TextMatcher()
    res = matcher.match(
        tokens=tokens,
        source_text=doc,
        recognized_text=cmd.argument,
        playback_cursor=tracker.playback_cursor,
        confirmed_cursor=tracker.confirmed_cursor,
        current_chunk_length=4,
    )

    assert res.status == MatchStatus.MATCHED
    assert res.best_candidate is not None
    snap = tracker.apply_completed_through(
        res.best_candidate.start_word_index,
        res.best_candidate.end_word_index,
    )
    assert snap.confirmed_cursor == 4
    assert snap.resume_cursor == 4  # Starts strictly after "writing" -> "the paragraph."
    assert snap.mode == ProgressMode.COMPLETED_THROUGH
    assert doc[tokens[snap.resume_cursor].start_char :] == "the paragraph."


def test_windowed_search_ignores_distant_repeated_phrase() -> None:
    middle = " ".join(f"filler{i}" for i in range(25))
    doc = f"I am writing now. {middle} Later I am resting."
    tokens = tokenize_document(doc)

    matcher = TextMatcher(lookback_words=4, lookahead_words=8)
    res = matcher.match(
        tokens=tokens,
        source_text=doc,
        recognized_text="I am",
        playback_cursor=0,
        confirmed_cursor=0,
        current_chunk_length=4,
    )

    assert res.status == MatchStatus.MATCHED
    assert res.best_candidate is not None
    assert res.best_candidate.start_word_index == 0
    assert res.best_candidate.end_word_index == 2


def test_repeated_words_and_phrases_inside_window_are_ambiguous() -> None:
    doc = "She wrote very very carefully today."
    tokens = tokenize_document(doc)
    tracker = ProgressTracker(total_words=len(tokens))
    matcher = TextMatcher()

    ambig = matcher.match(
        tokens=tokens,
        source_text=doc,
        recognized_text="very",
        playback_cursor=0,
        confirmed_cursor=0,
        current_chunk_length=6,
    )
    assert ambig.status == MatchStatus.AMBIGUOUS
    assert tracker.confirmed_cursor == 0
    assert tracker.resume_cursor == 0

    # Longer phrase disambiguates cleanly.
    resolved = matcher.match(
        tokens=tokens,
        source_text=doc,
        recognized_text="very carefully",
        playback_cursor=0,
        confirmed_cursor=0,
        current_chunk_length=6,
    )
    assert resolved.status == MatchStatus.MATCHED
    assert resolved.best_candidate is not None
    assert resolved.best_candidate.matched_text == "very carefully"


def test_similar_phrases_inside_window_trigger_ambiguity() -> None:
    doc = "We walk to work and then walk to park."
    tokens = tokenize_document(doc)
    matcher = TextMatcher()

    res = matcher.match(
        tokens=tokens,
        source_text=doc,
        recognized_text="walk to",
        playback_cursor=0,
        confirmed_cursor=0,
        current_chunk_length=9,
    )
    assert res.status == MatchStatus.AMBIGUOUS


def test_partial_match_and_minor_asr_typo_with_punctuation_preserved() -> None:
    doc = 'Wait, "Well-known" authors write clearly!'
    tokens = tokenize_document(doc)
    matcher = TextMatcher()

    res = matcher.match(
        tokens=tokens,
        source_text=doc,
        recognized_text="well known authors writ",
        playback_cursor=0,
        confirmed_cursor=0,
        current_chunk_length=5,
    )
    assert res.status == MatchStatus.MATCHED
    assert res.best_candidate is not None
    assert res.best_candidate.matched_text == '"Well-known" authors write'
    assert res.best_candidate.start_word_index == 1
    assert res.best_candidate.end_word_index == 4


def test_low_confidence_and_empty_recognition_never_advance_progress() -> None:
    doc = "Hi, I am writing the paragraph."
    tokens = tokenize_document(doc)
    tracker = ProgressTracker(total_words=len(tokens))
    matcher = TextMatcher()

    empty_res = matcher.match(tokens, doc, "   ", playback_cursor=0, confirmed_cursor=0)
    assert empty_res.status == MatchStatus.EMPTY_INPUT

    low_res = matcher.match(
        tokens, doc, "banana umbrella rocket", playback_cursor=0, confirmed_cursor=0
    )
    assert low_res.status == MatchStatus.LOW_CONFIDENCE
    assert tracker.confirmed_cursor == 0
    assert tracker.resume_cursor == 0


def test_checkpoints_near_document_start_and_end_boundaries() -> None:
    doc = "First second third fourth fifth sixth."
    tokens = tokenize_document(doc)
    matcher = TextMatcher()

    start_res = matcher.match(
        tokens=tokens,
        source_text=doc,
        recognized_text="First second",
        playback_cursor=0,
        confirmed_cursor=0,
        current_chunk_length=4,
    )
    assert start_res.status == MatchStatus.MATCHED
    assert start_res.best_candidate is not None
    assert start_res.best_candidate.start_word_index == 0
    assert start_res.best_candidate.end_word_index == 2

    end_res = matcher.match(
        tokens=tokens,
        source_text=doc,
        recognized_text="fifth sixth",
        playback_cursor=4,
        confirmed_cursor=4,
        current_chunk_length=2,
    )
    assert end_res.status == MatchStatus.MATCHED
    assert end_res.best_candidate is not None
    assert end_res.best_candidate.start_word_index == 4
    assert end_res.best_candidate.end_word_index == 6
    assert end_res.best_candidate.matched_text == "fifth sixth."


def test_single_word_checkpoint_does_not_jump_forward_to_next_line() -> None:
    doc = "I went down the lane.\nThen I saw the bright lamp shining."
    tokens = tokenize_document(doc)
    matcher = TextMatcher()  # Default lookback=12, lookahead=1

    # Currently spoken chunk is "I went down the lane." (words 0..5).
    # User speaks a slightly misheard word similar to "lamp" on the unread next line:
    res = matcher.match(
        tokens=tokens,
        source_text=doc,
        recognized_text="lamp",
        playback_cursor=0,
        confirmed_cursor=0,
        current_chunk_length=5,
    )
    assert res.status == MatchStatus.LOW_CONFIDENCE

    # User speaks "lane" -> matches word 4 inside spoken chunk, never jumping to next line.
    res_back = matcher.match(
        tokens=tokens,
        source_text=doc,
        recognized_text="lane",
        playback_cursor=0,
        confirmed_cursor=0,
        current_chunk_length=5,
    )
    assert res_back.status == MatchStatus.MATCHED
    assert res_back.best_candidate is not None
    assert res_back.best_candidate.start_word_index == 4
