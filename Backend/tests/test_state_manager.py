"""Unit tests for the explicit 9-state StateManager and concurrency guards."""

from __future__ import annotations

import pytest

from pacewrite_backend.core.state_manager import (
    ConcurrencyGuardError,
    InvalidStateTransitionError,
    StateManager,
)
from pacewrite_backend.models import AppState


def test_valid_full_dictation_cycle_transitions() -> None:
    events: list[tuple[AppState, AppState, str]] = []
    sm = StateManager(on_transition=lambda prev, nxt, why: events.append((prev, nxt, why)))

    assert sm.state == AppState.READY
    sm.transition_to(AppState.LOADING, "loading model")
    sm.transition_to(AppState.SPEAKING, "chunk 0")
    sm.transition_to(AppState.LISTENING, "tts finished")
    sm.transition_to(AppState.TRANSCRIBING, "vad ended")
    sm.transition_to(AppState.MATCHING, "got transcript")
    sm.transition_to(AppState.SPEAKING, "advancing")
    sm.transition_to(AppState.COMPLETED, "end of doc")
    sm.transition_to(AppState.READY, "reset")

    assert sm.state == AppState.READY
    assert [e[1] for e in events] == [
        AppState.LOADING,
        AppState.SPEAKING,
        AppState.LISTENING,
        AppState.TRANSCRIBING,
        AppState.MATCHING,
        AppState.SPEAKING,
        AppState.COMPLETED,
        AppState.READY,
    ]


def test_repeated_and_invalid_transitions_are_rejected() -> None:
    sm = StateManager()
    with pytest.raises(InvalidStateTransitionError):
        sm.transition_to(AppState.READY)

    with pytest.raises(InvalidStateTransitionError):
        sm.transition_to(AppState.LISTENING)

    with pytest.raises(InvalidStateTransitionError):
        sm.transition_to(AppState.COMPLETED)

    sm.transition_to(AppState.SPEAKING)
    with pytest.raises(InvalidStateTransitionError):
        sm.transition_to(AppState.SPEAKING)
    with pytest.raises(InvalidStateTransitionError):
        sm.transition_to(AppState.MATCHING)


def test_pause_tracks_origin_state_and_resumes_cleanly() -> None:
    sm = StateManager()
    sm.transition_to(AppState.SPEAKING)
    sm.transition_to(AppState.LISTENING)
    sm.transition_to(AppState.PAUSED)

    assert sm.paused_from == AppState.LISTENING
    sm.transition_to(AppState.LISTENING)
    assert sm.paused_from is None


def test_turn_and_session_tokens_reject_stale_results() -> None:
    sm = StateManager()
    s1, t1 = sm.start_new_session()
    assert sm.is_current_turn(s1, t1)

    s1_again, t2 = sm.bump_turn()
    assert s1_again == s1
    assert t2 > t1
    assert not sm.is_current_turn(s1, t1)
    assert sm.is_current_turn(s1, t2)

    s2, t3 = sm.start_new_session()
    assert s2 > s1
    assert not sm.is_current_turn(s1, t2)
    assert sm.is_current_turn(s2, t3)


def test_tts_and_mic_guards_prevent_concurrent_instances() -> None:
    sm = StateManager()
    sm.acquire_tts()
    with pytest.raises(ConcurrencyGuardError):
        sm.acquire_tts()
    with pytest.raises(ConcurrencyGuardError):
        sm.acquire_mic()
    sm.release_tts()

    sm.acquire_mic()
    with pytest.raises(ConcurrencyGuardError):
        sm.acquire_mic()
    with pytest.raises(ConcurrencyGuardError):
        sm.acquire_tts()
    sm.release_mic()


def test_error_state_releases_active_device_locks() -> None:
    sm = StateManager()
    sm.transition_to(AppState.SPEAKING)
    sm.acquire_tts()
    sm.transition_to(AppState.ERROR, "tts crash")

    assert sm.state == AppState.ERROR
    assert sm.last_error == "tts crash"
    assert sm.tts_active is False
    assert sm.mic_active is False

    sm.transition_to(AppState.READY)
    assert sm.last_error is None
