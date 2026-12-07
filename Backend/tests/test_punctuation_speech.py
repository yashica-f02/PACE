"""Tests for speaking punctuation/symbols aloud while preserving word character spans."""

from __future__ import annotations

from pacewrite_backend.nlp.punctuation_speech import expand_punctuation_for_speech


def test_expands_comma_full_stop_and_common_symbols() -> None:
    text = "Hello, world! Are we done?"
    plan = expand_punctuation_for_speech(text)
    assert plan.spoken_text == (
        "Hello comma world exclamation mark Are we done question mark"
    )

    dot_plan = expand_punctuation_for_speech("Write clearly.")
    assert dot_plan.spoken_text == "Write clearly full stop"


def test_preserves_contractions_decimals_and_handles_ellipsis_and_slashes() -> None:
    plan = expand_punctuation_for_speech("Wait... don't write 3.14 // yet.")
    assert "don't" in plan.spoken_text
    assert "3 point 14" in plan.spoken_text
    assert "ellipsis" in plan.spoken_text
    assert "slash slash" in plan.spoken_text
    assert plan.spoken_text.endswith("full stop")


def test_map_spoken_span_aligns_back_to_original_offsets() -> None:
    src = "Hello, world."
    plan = expand_punctuation_for_speech(src)
    # Locate "world" inside plan.spoken_text and verify mapped offset inside src
    w_off = plan.spoken_text.index("world")
    orig_off, orig_len = plan.map_spoken_span(w_off, 5)
    assert src[orig_off : orig_off + orig_len] == "world"

    c_off = plan.spoken_text.index("comma")
    c_orig_off, c_orig_len = plan.map_spoken_span(c_off, 5)
    assert src[c_orig_off : c_orig_off + c_orig_len] == ","
