"""Explicit finite state machine and concurrency guards for PaceWrite."""

from __future__ import annotations

import threading
from typing import Callable

from pacewrite_backend.models import AppState


class InvalidStateTransitionError(RuntimeError):
    """Raised when an invalid or repeated state transition is requested."""


class ConcurrencyGuardError(RuntimeError):
    """Raised when concurrent TTS playback or microphone capture is attempted."""


VALID_TRANSITIONS: dict[AppState, frozenset[AppState]] = {
    AppState.READY: frozenset({AppState.LOADING, AppState.SPEAKING, AppState.ERROR}),
    AppState.LOADING: frozenset({AppState.READY, AppState.SPEAKING, AppState.ERROR}),
    AppState.SPEAKING: frozenset(
        {AppState.LISTENING, AppState.PAUSED, AppState.COMPLETED, AppState.READY, AppState.ERROR}
    ),
    AppState.LISTENING: frozenset(
        {AppState.TRANSCRIBING, AppState.PAUSED, AppState.READY, AppState.ERROR}
    ),
    AppState.TRANSCRIBING: frozenset(
        {AppState.MATCHING, AppState.PAUSED, AppState.READY, AppState.ERROR}
    ),
    AppState.MATCHING: frozenset(
        {AppState.SPEAKING, AppState.LISTENING, AppState.PAUSED, AppState.COMPLETED, AppState.READY, AppState.ERROR}
    ),
    AppState.PAUSED: frozenset(
        {AppState.SPEAKING, AppState.LISTENING, AppState.COMPLETED, AppState.READY, AppState.ERROR}
    ),
    AppState.COMPLETED: frozenset({AppState.READY, AppState.LOADING, AppState.SPEAKING, AppState.ERROR}),
    AppState.ERROR: frozenset({AppState.READY, AppState.LOADING, AppState.SPEAKING}),
}


class StateManager:
    """Thread-safe explicit state machine with session/turn stale-result guards."""

    def __init__(
        self,
        initial_state: AppState = AppState.READY,
        on_transition: Callable[[AppState, AppState, str], None] | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._state: AppState = initial_state
        self._paused_from: AppState | None = None
        self._session_id: int = 0
        self._turn_id: int = 0
        self._tts_active: bool = False
        self._mic_active: bool = False
        self._last_error: str | None = None
        self._on_transition = on_transition

    @property
    def state(self) -> AppState:
        """Current application state."""
        with self._lock:
            return self._state

    @property
    def session_id(self) -> int:
        """Monotonic active session counter."""
        with self._lock:
            return self._session_id

    @property
    def turn_id(self) -> int:
        """Monotonic active turn counter within a session."""
        with self._lock:
            return self._turn_id

    @property
    def paused_from(self) -> AppState | None:
        """State active immediately before entering PAUSED."""
        with self._lock:
            return self._paused_from

    @property
    def tts_active(self) -> bool:
        """Whether a TTS playback instance currently holds the lock."""
        with self._lock:
            return self._tts_active

    @property
    def mic_active(self) -> bool:
        """Whether a microphone capture instance currently holds the lock."""
        with self._lock:
            return self._mic_active

    @property
    def last_error(self) -> str | None:
        """Most recent error message when in ERROR state."""
        with self._lock:
            return self._last_error

    def can_transition(self, target: AppState) -> bool:
        """Return True if transitioning from current state to target is permitted."""
        with self._lock:
            if target == self._state:
                return False
            return target in VALID_TRANSITIONS[self._state]

    def transition_to(self, target: AppState, reason: str = "") -> AppState:
        """Validate and execute state transition, raising on invalid/repeated moves."""
        callback: Callable[[AppState, AppState, str], None] | None = None
        previous: AppState
        with self._lock:
            previous = self._state
            if target == previous:
                raise InvalidStateTransitionError(
                    f"Repeated state transition rejected: already in {previous.value}."
                )
            if target not in VALID_TRANSITIONS[previous]:
                raise InvalidStateTransitionError(
                    f"Invalid state transition: {previous.value} -> {target.value}."
                )

            if target == AppState.PAUSED:
                self._paused_from = previous
            elif previous == AppState.PAUSED and target != AppState.ERROR:
                self._paused_from = None

            if target == AppState.ERROR:
                self._last_error = reason or "Unknown error"
                self._tts_active = False
                self._mic_active = False
            elif previous == AppState.ERROR and target == AppState.READY:
                self._last_error = None

            if target in (AppState.READY, AppState.COMPLETED):
                self._tts_active = False
                self._mic_active = False
                self._paused_from = None

            self._state = target
            callback = self._on_transition

        if callback is not None:
            callback(previous, target, reason)
        return target

    def start_new_session(self) -> tuple[int, int]:
        """Increment session_id and reset turn_id, returning (session_id, turn_id)."""
        with self._lock:
            self._session_id += 1
            self._turn_id += 1
            self._tts_active = False
            self._mic_active = False
            self._paused_from = None
            return self._session_id, self._turn_id

    def bump_turn(self) -> tuple[int, int]:
        """Invalidate any in-flight async work from earlier turns."""
        with self._lock:
            self._turn_id += 1
            return self._session_id, self._turn_id

    def is_current_turn(self, session_id: int, turn_id: int) -> bool:
        """Return True iff the given token matches the active session and turn."""
        with self._lock:
            return session_id == self._session_id and turn_id == self._turn_id

    def acquire_tts(self) -> None:
        """Acquire exclusive TTS playback guard."""
        with self._lock:
            if self._tts_active:
                raise ConcurrencyGuardError("TTS playback is already active.")
            if self._mic_active:
                raise ConcurrencyGuardError("Cannot start TTS while microphone is active.")
            self._tts_active = True

    def release_tts(self) -> None:
        """Release TTS playback guard."""
        with self._lock:
            self._tts_active = False

    def acquire_mic(self) -> None:
        """Acquire exclusive microphone capture guard."""
        with self._lock:
            if self._mic_active:
                raise ConcurrencyGuardError("Microphone capture is already active.")
            if self._tts_active:
                raise ConcurrencyGuardError("Cannot open microphone while TTS is active.")
            self._mic_active = True

    def release_mic(self) -> None:
        """Release microphone capture guard."""
        with self._lock:
            self._mic_active = False
