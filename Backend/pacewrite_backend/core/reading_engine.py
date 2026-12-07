"""Session orchestrator driving the PaceWrite dictation workflow."""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, replace
from typing import Callable

from config import PaceWriteConfig
from pacewrite_backend.audio.command_parser import CommandParser, CommandType
from pacewrite_backend.audio.interfaces import MicrophoneBackend, STTBackend, TTSBackend
from pacewrite_backend.core.adaptive_controller import AdaptiveController, PaceUpdate
from pacewrite_backend.core.chunk_generator import ChunkGenerator, tokenize_document
from pacewrite_backend.core.progress_tracker import ProgressTracker
from pacewrite_backend.core.state_manager import StateManager
from pacewrite_backend.core.text_matcher import (
    MatchStatus,
    TextMatcher,
    normalize_speech_words,
)
from pacewrite_backend.nlp.punctuation_speech import expand_punctuation_for_speech
from pacewrite_backend.models import (
    AppState,
    Chunk,
    CursorSnapshot,
    DocumentToken,
    STTResult,
)


@dataclass
class EngineCallbacks:
    """UI-agnostic observer callbacks emitted by ReadingEngine."""

    on_state_changed: Callable[[AppState, AppState, str], None] | None = None
    on_chunk_changed: Callable[[Chunk | None], None] | None = None
    on_progress_updated: Callable[[CursorSnapshot], None] | None = None
    on_transcript_received: Callable[[STTResult], None] | None = None
    on_pace_updated: Callable[[PaceUpdate], None] | None = None
    on_status_message: Callable[[str], None] | None = None
    on_error: Callable[[str], None] | None = None
    on_mic_level: Callable[[float], None] | None = None
    on_word_spoken: Callable[[int, int], None] | None = None  # doc_start_char, doc_end_char
    on_muted_speech_detected: Callable[[], None] | None = None
    on_pause_timer_started: Callable[[int, int, float], None] | None = None  # start_char, end_char, seconds
    on_pause_timer_stopped: Callable[[], None] | None = None


class ReadingEngine:
    """Coordinates state machine, chunking, TTS, mic capture, STT, matching, and pacing."""

    def __init__(
        self,
        config: PaceWriteConfig,
        tts: TTSBackend,
        stt: STTBackend,
        microphone: MicrophoneBackend,
        callbacks: EngineCallbacks | None = None,
        clock: Callable[[], float] = time.monotonic,
        max_silent_retries: int = 2,
    ) -> None:
        self._config = config.validated()
        self._tts = tts
        self._stt = stt
        self._microphone = microphone
        self._callbacks = callbacks or EngineCallbacks()
        self._clock = clock
        self._max_silent_retries = max(0, max_silent_retries)

        self._state_manager = StateManager(on_transition=self._handle_state_transition)
        self._chunk_generator = ChunkGenerator(
            min_chunk_size=self._config.min_chunk_size,
            max_chunk_size=self._config.max_chunk_size,
            phrase_chunking=self._config.phrase_chunking,
        )
        self._command_parser = CommandParser(aliases=self._config.command_aliases)
        self._text_matcher = TextMatcher(
            match_threshold=self._config.match_threshold,
            ambiguity_margin=self._config.ambiguity_margin,
            lookback_words=self._config.search_lookback_words,
            lookahead_words=self._config.search_lookahead_words,
        )
        self._progress = ProgressTracker(0)
        self._adaptive = AdaptiveController(self._config)

        self._lock = threading.RLock()
        self._source_text: str = ""
        self._tokens: list[DocumentToken] = []
        self._current_chunk: Chunk | None = None
        self._tts_rate_wpm: int = self._config.tts_rate_wpm
        self._mic_stop_event = threading.Event()

        # Active writing timer tracking (excludes paused intervals).
        self._writing_started_at: float | None = None
        self._accumulated_writing_s: float = 0.0
        self._silent_retries: int = 0
        self._active_mic_thread: threading.Thread | None = None
        self._mic_enabled: bool = True
        self._passive_stop_event = threading.Event()
        self._passive_thread: threading.Thread | None = None
        self._muted_timer_stop = threading.Event()
        self._muted_timer_thread: threading.Thread | None = None
        self._paused_listener_stop = threading.Event()
        self._paused_listener_thread: threading.Thread | None = None

        self._event_queue: queue.Queue[tuple[str, tuple[object, ...]]] = queue.Queue()
        self._stop_worker = False
        self._worker = threading.Thread(
            target=self._run_loop, name="PaceWriteEngineLoop", daemon=True
        )
        self._worker.start()

    @property
    def state(self) -> AppState:
        """Current application state."""
        return self._state_manager.state

    @property
    def state_manager(self) -> StateManager:
        """Underlying StateManager instance."""
        return self._state_manager

    @property
    def progress(self) -> ProgressTracker:
        """Current ProgressTracker instance."""
        return self._progress

    @property
    def adaptive(self) -> AdaptiveController:
        """Current AdaptiveController instance."""
        return self._adaptive

    @property
    def current_chunk(self) -> Chunk | None:
        """Currently active chunk being spoken or awaiting checkpoint."""
        with self._lock:
            return self._current_chunk

    @property
    def tts_rate_wpm(self) -> int:
        """Current TTS speaking rate in WPM."""
        with self._lock:
            return self._tts_rate_wpm

    @property
    def mic_enabled(self) -> bool:
        """Whether automatic checkpoint microphone listening is enabled."""
        with self._lock:
            return self._mic_enabled

    def set_mic_enabled(self, enabled: bool) -> None:
        """Toggle microphone listening On/Off during a session."""
        enabled_bool = bool(enabled)
        with self._lock:
            self._mic_enabled = enabled_bool
            cur = self._state_manager.state
            if not enabled_bool:
                self._stop_muted_auto_advance()
                self._stop_paused_voice_listener()
                self._emit_pause_timer_stopped()
                if cur == AppState.LISTENING:
                    self._pause_writing_clock()
                    self._state_manager.bump_turn()
                    self._mic_stop_event.set()
                    self._state_manager.release_mic()
                    if self._state_manager.can_transition(AppState.PAUSED):
                        self._state_manager.transition_to(AppState.PAUSED, "Mic is Off")
                    self._start_passive_monitor()
                elif cur == AppState.PAUSED:
                    self._start_passive_monitor()
            else:
                self._stop_paused_voice_listener()
                self._stop_passive_monitor()
                if cur == AppState.PAUSED and self._current_chunk is not None:
                    session_id, turn_id = self._state_manager.bump_turn()
                    self._resume_writing_clock()
                    self._event_queue.put(("start_listening", (session_id, turn_id)))

    def update_config(self, config: PaceWriteConfig) -> None:
        """Apply updated configuration settings."""
        with self._lock:
            self._config = config.validated()
            self._chunk_generator = ChunkGenerator(
                min_chunk_size=self._config.min_chunk_size,
                max_chunk_size=self._config.max_chunk_size,
                phrase_chunking=self._config.phrase_chunking,
            )
            self._command_parser = CommandParser(aliases=self._config.command_aliases)
            self._text_matcher = TextMatcher(
                match_threshold=self._config.match_threshold,
                ambiguity_margin=self._config.ambiguity_margin,
                lookback_words=self._config.search_lookback_words,
                lookahead_words=self._config.search_lookahead_words,
            )
            self._tts_rate_wpm = self._config.tts_rate_wpm
            self._adaptive.set_adaptive_mode(
                enabled=self._config.adaptive_chunking,
                fixed_chunk_size=self._config.fixed_chunk_size,
            )

    def start(self, text: str) -> bool:
        """Start a new dictation session for the supplied document text."""
        tokens = tokenize_document(text)
        if not tokens:
            self._emit_error("Please enter or paste non-empty text before starting.")
            return False

        if self._state_manager.state not in (
            AppState.READY,
            AppState.COMPLETED,
            AppState.ERROR,
        ):
            self._emit_error(
                f"Cannot start a new session while in state {self._state_manager.state.value}."
            )
            return False

        voices = self._tts.list_voices()
        if not voices:
            msg = "No Windows TTS voices detected. Please install a system speech voice."
            self._transition_to_error(msg)
            return False

        with self._lock:
            if self._state_manager.state == AppState.ERROR:
                self._state_manager.transition_to(AppState.READY, "Starting fresh session")
            self._source_text = text
            self._tokens = tokens
            self._current_chunk = None
            self._progress.reset(len(tokens))
            self._adaptive = AdaptiveController(self._config)
            self._tts_rate_wpm = self._config.tts_rate_wpm
            self._writing_started_at = None
            self._accumulated_writing_s = 0.0
            self._silent_retries = 0
            session_id, turn_id = self._state_manager.start_new_session()

        self._emit_progress(self._progress.snapshot())
        self._event_queue.put(("start_session", (session_id, turn_id)))
        return True

    def pause(self) -> None:
        """Pause the active dictation session safely."""
        self._stop_muted_auto_advance()
        self._emit_pause_timer_stopped()
        with self._lock:
            cur = self._state_manager.state
            if cur not in (
                AppState.SPEAKING,
                AppState.LISTENING,
                AppState.TRANSCRIBING,
                AppState.MATCHING,
            ):
                return
            self._pause_writing_clock()
            self._state_manager.bump_turn()
            self._mic_stop_event.set()
        self._tts.stop()
        with self._lock:
            self._state_manager.release_tts()
            self._state_manager.release_mic()
            if self._state_manager.can_transition(AppState.PAUSED):
                self._state_manager.transition_to(AppState.PAUSED, "User paused")
        if self._mic_enabled:
            self._start_paused_voice_listener()

    def resume(self) -> None:
        """Resume a paused dictation session."""
        self._stop_paused_voice_listener()
        with self._lock:
            if self._state_manager.state != AppState.PAUSED:
                return
            session_id, turn_id = self._state_manager.bump_turn()
            paused_from = self._state_manager.paused_from
        self._event_queue.put(("resume_session", (session_id, turn_id, paused_from)))

    def stop(self) -> None:
        """Stop the current session and return to READY, discarding queued events."""
        self._stop_muted_auto_advance()
        self._stop_paused_voice_listener()
        self._stop_passive_monitor()
        self._emit_pause_timer_stopped()
        with self._lock:
            self._state_manager.start_new_session()
            self._mic_stop_event.set()
            self._writing_started_at = None
            self._accumulated_writing_s = 0.0
            self._current_chunk = None
            self._drain_event_queue_locked()
        self._tts.stop()
        with self._lock:
            self._state_manager.release_tts()
            self._state_manager.release_mic()
            if self._state_manager.state != AppState.READY and self._state_manager.can_transition(AppState.READY):
                self._state_manager.transition_to(AppState.READY, "Session stopped")
        self._emit_chunk(None)

    def repeat(self) -> None:
        """Repeat the current chunk from its beginning."""
        self._stop_paused_voice_listener()
        with self._lock:
            cur = self._state_manager.state
            if cur not in (
                AppState.SPEAKING,
                AppState.LISTENING,
                AppState.TRANSCRIBING,
                AppState.MATCHING,
                AppState.PAUSED,
                AppState.COMPLETED,
            ):
                return
            session_id, turn_id = self._state_manager.bump_turn()
            self._mic_stop_event.set()
            if self._current_chunk is not None:
                self._progress.apply_repeat_from(self._current_chunk.start_word_index)
        self._tts.stop()
        with self._lock:
            self._state_manager.release_tts()
            self._state_manager.release_mic()
        self._event_queue.put(("speak_next", (session_id, turn_id)))

    def manual_next(self) -> None:
        """Manually advance past the current chunk without voice recognition."""
        self._stop_paused_voice_listener()
        with self._lock:
            cur = self._state_manager.state
            if cur not in (
                AppState.SPEAKING,
                AppState.LISTENING,
                AppState.TRANSCRIBING,
                AppState.MATCHING,
                AppState.PAUSED,
            ):
                return
            session_id, turn_id = self._state_manager.bump_turn()
            self._mic_stop_event.set()
            if self._current_chunk is not None:
                snap = self._progress.apply_manual_next(self._current_chunk.end_word_index)
                self._emit_progress(snap)
        self._tts.stop()
        with self._lock:
            self._state_manager.release_tts()
            self._state_manager.release_mic()
        self._event_queue.put(("advance_after_manual", (session_id, turn_id)))

    def set_tts_rate_wpm(self, rate_wpm: int) -> None:
        """Update speaking rate (80-350 WPM) independently of chunk sizing."""
        with self._lock:
            clamped = max(80, min(int(rate_wpm), 350))
            self._tts_rate_wpm = clamped
            self._config.tts_rate_wpm = clamped

    def set_tts_voice_id(self, voice_id: str) -> None:
        """Update active TTS voice ID."""
        with self._lock:
            self._config.tts_voice_id = str(voice_id)

    def set_speak_punctuation(self, enabled: bool) -> None:
        """Enable or disable speaking punctuation/symbol names aloud."""
        with self._lock:
            self._config.speak_punctuation = bool(enabled)

    def set_adaptive_chunking(self, enabled: bool, fixed_chunk_size: int | None = None) -> None:
        """Toggle adaptive chunking or update fixed chunk size safely."""
        with self._lock:
            self._config.adaptive_chunking = bool(enabled)
            if fixed_chunk_size is not None:
                self._config.fixed_chunk_size = max(
                    self._config.min_chunk_size,
                    min(int(fixed_chunk_size), self._config.max_chunk_size),
                )
            self._adaptive.set_adaptive_mode(
                enabled=self._config.adaptive_chunking,
                fixed_chunk_size=self._config.fixed_chunk_size,
            )

    def confirm_manual_progress(self, corrected_text: str | None = None) -> None:
        """Manually confirm current chunk or evaluate user-corrected transcript text."""
        with self._lock:
            cur = self._state_manager.state
            if cur not in (
                AppState.SPEAKING,
                AppState.LISTENING,
                AppState.TRANSCRIBING,
                AppState.MATCHING,
                AppState.PAUSED,
            ):
                return
            session_id, turn_id = self._state_manager.bump_turn()
            self._mic_stop_event.set()
        self._tts.stop()
        with self._lock:
            self._state_manager.release_tts()
            self._state_manager.release_mic()
        self._event_queue.put(
            ("confirm_manual_progress", (session_id, turn_id, corrected_text))
        )
    def trigger_manual_listen(self) -> None:
        """Manual microphone fallback: stop TTS if speaking and open mic for listening."""
        with self._lock:
            cur = self._state_manager.state
            if cur not in (AppState.SPEAKING, AppState.PAUSED, AppState.LISTENING):
                return
            if cur == AppState.LISTENING:
                return
            session_id, turn_id = self._state_manager.bump_turn()
        self._tts.stop()
        with self._lock:
            self._state_manager.release_tts()
        self._event_queue.put(("start_listening", (session_id, turn_id)))

    def shutdown(self) -> None:
        """Cleanly stop workers and release TTS/STT backends."""
        self.stop()
        self._stop_worker = True
        self._event_queue.put(("shutdown", ()))
        if self._worker.is_alive():
            self._worker.join(timeout=2.0)
        self._tts.shutdown()
        if self._stt.is_loaded():
            self._stt.unload()

    def _run_loop(self) -> None:
        while not self._stop_worker:
            try:
                event, payload = self._event_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            if event == "shutdown":
                break

            try:
                if event == "start_session":
                    self._handle_start_session(*payload)  # type: ignore[misc]
                elif event == "resume_session":
                    self._handle_resume_session(*payload)  # type: ignore[misc]
                elif event == "speak_next":
                    self._handle_speak_next(*payload)  # type: ignore[misc]
                elif event == "advance_after_manual":
                    self._handle_advance_after_manual(*payload)  # type: ignore[misc]
                elif event == "tts_finished":
                    self._handle_tts_finished(*payload)  # type: ignore[misc]
                elif event == "tts_error":
                    self._handle_tts_error(*payload)  # type: ignore[misc]
                elif event == "start_listening":
                    self._handle_start_listening(*payload)  # type: ignore[misc]
                elif event == "mic_captured":
                    self._handle_mic_captured(*payload)  # type: ignore[misc]
                elif event == "confirm_manual_progress":
                    self._handle_confirm_manual_progress(*payload)  # type: ignore[misc]
                elif event == "muted_pause_completed":
                    self._handle_muted_pause_completed(*payload)  # type: ignore[misc]
            except Exception as exc:
                self._transition_to_error(f"Unexpected session error: {exc}")

    def _handle_start_session(self, session_id: int, turn_id: int) -> None:
        if not self._state_manager.is_current_turn(session_id, turn_id):
            return

        if not self._stt.is_loaded():
            self._state_manager.transition_to(AppState.LOADING, "Loading speech recognition")
            self._emit_status("Loading speech recognition model...")
            try:
                self._stt.load()
            except Exception as exc:
                if self._state_manager.is_current_turn(session_id, turn_id):
                    self._transition_to_error(f"Failed to load speech model: {exc}")
                return

        if not self._state_manager.is_current_turn(session_id, turn_id):
            return
        self._speak_next_chunk(session_id, turn_id)

    def _handle_resume_session(
        self, session_id: int, turn_id: int, paused_from: AppState | None
    ) -> None:
        if not self._state_manager.is_current_turn(session_id, turn_id):
            return
        if self._state_manager.state != AppState.PAUSED:
            return

        self._resume_writing_clock()
        if paused_from == AppState.LISTENING and self._current_chunk is not None:
            chunk = self._current_chunk
            pause_s = self._compute_pause_duration_s(chunk.word_count)
            if self._config.auto_advance_after_pause:
                self._emit_pause_timer_started(chunk.start_char, chunk.end_char, pause_s)
            if self._mic_enabled:
                self._start_listening(
                    session_id,
                    turn_id,
                    no_speech_timeout_s=pause_s if self._config.auto_advance_after_pause else None,
                )
            elif self._config.auto_advance_after_pause:
                self._start_muted_auto_advance(session_id, turn_id, pause_s)
        else:
            self._speak_next_chunk(session_id, turn_id)

    def _handle_speak_next(self, session_id: int, turn_id: int) -> None:
        if not self._state_manager.is_current_turn(session_id, turn_id):
            return
        self._speak_next_chunk(session_id, turn_id)

    def _handle_advance_after_manual(self, session_id: int, turn_id: int) -> None:
        if not self._state_manager.is_current_turn(session_id, turn_id):
            return
        if self._progress.is_completed():
            self._transition_to_completed()
            return
        self._speak_next_chunk(session_id, turn_id)

    def _speak_next_chunk(self, session_id: int, turn_id: int) -> None:
        self._stop_muted_auto_advance()
        self._stop_paused_voice_listener()
        self._stop_passive_monitor()
        self._emit_pause_timer_stopped()
        prev_mic_thread = self._active_mic_thread
        if prev_mic_thread is not None and prev_mic_thread.is_alive():
            self._mic_stop_event.set()
            prev_mic_thread.join(timeout=1.0)

        with self._lock:
            if not self._state_manager.is_current_turn(session_id, turn_id):
                return
            if self._progress.is_completed():
                self._transition_to_completed()
                return

            target_size = self._adaptive.current_chunk_size
            next_chunk_id = (
                0 if self._current_chunk is None else self._current_chunk.chunk_id + 1
            )
            chunk = self._chunk_generator.generate_next_chunk(
                tokens=self._tokens,
                source_text=self._source_text,
                start_word_index=self._progress.resume_cursor,
                target_size=target_size,
                chunk_id=next_chunk_id,
            )
            if chunk is None:
                self._transition_to_completed()
                return

            self._current_chunk = chunk
            snap = self._progress.mark_playback_started(chunk.start_word_index)

            # Transition cleanly into SPEAKING (via PAUSED if currently in an active non-MATCHING phase).
            cur = self._state_manager.state
            if cur in (AppState.SPEAKING, AppState.LISTENING, AppState.TRANSCRIBING):
                self._state_manager.transition_to(AppState.PAUSED, "Switching chunk")
            if self._state_manager.state != AppState.SPEAKING:
                self._state_manager.transition_to(AppState.SPEAKING, f"Chunk {chunk.chunk_id}")

            self._state_manager.acquire_tts()
            voice_id = self._resolve_voice_id()
            rate_wpm = self._tts_rate_wpm
            speak_punct = bool(self._config.speak_punctuation)

        self._emit_chunk(chunk)
        self._emit_progress(snap)

        def on_finished(interrupted: bool) -> None:
            self._event_queue.put(("tts_finished", (session_id, turn_id, interrupted)))

        def on_error(err_msg: str) -> None:
            self._event_queue.put(("tts_error", (session_id, turn_id, err_msg)))

        chunk_base_char = chunk.start_char
        plan = expand_punctuation_for_speech(chunk.text) if speak_punct else None
        text_to_speak = plan.spoken_text if (plan is not None and plan.spoken_text) else chunk.text

        def on_word(offset: int, length: int) -> None:
            if self._callbacks.on_word_spoken is not None:
                if plan is not None:
                    orig_off, orig_len = plan.map_spoken_span(offset, length)
                else:
                    orig_off, orig_len = offset, length
                start_c = chunk_base_char + max(0, orig_off)
                end_c = start_c + max(0, orig_len)
                self._callbacks.on_word_spoken(start_c, end_c)

        try:
            self._tts.speak(
                text=text_to_speak,
                voice_id=voice_id,
                rate_wpm=rate_wpm,
                on_finished=on_finished,
                on_error=on_error,
                on_word=on_word,
            )
        except Exception as exc:
            self._state_manager.release_tts()
            self._transition_to_error(f"TTS playback failed: {exc}")

    def _handle_tts_finished(
        self, session_id: int, turn_id: int, interrupted: bool
    ) -> None:
        self._state_manager.release_tts()
        if interrupted or not self._state_manager.is_current_turn(session_id, turn_id):
            return
        if self._state_manager.state != AppState.SPEAKING:
            return

        settle_s = self._config.post_tts_settle_ms / 1000.0
        if settle_s > 0:
            time.sleep(settle_s)
            if not self._state_manager.is_current_turn(session_id, turn_id):
                return
            if self._state_manager.state != AppState.SPEAKING:
                return

        self._reset_writing_clock()
        chunk = self._current_chunk
        pause_s = self._compute_pause_duration_s(chunk.word_count if chunk else 4)
        if chunk is not None and self._config.auto_advance_after_pause:
            self._emit_pause_timer_started(chunk.start_char, chunk.end_char, pause_s)

        if not self._mic_enabled:
            if self._config.auto_advance_after_pause and chunk is not None:
                self._start_muted_auto_advance(session_id, turn_id, pause_s)
            else:
                self._pause_writing_clock()
                if self._state_manager.can_transition(AppState.PAUSED):
                    self._state_manager.transition_to(
                        AppState.PAUSED, "Mic is Off — tap Mic On or Repeat/Next"
                    )
                self._start_passive_monitor()
            return
        self._start_listening(
            session_id,
            turn_id,
            no_speech_timeout_s=pause_s if self._config.auto_advance_after_pause else None,
        )

    def _handle_tts_error(self, session_id: int, turn_id: int, error_msg: str) -> None:
        self._state_manager.release_tts()
        if not self._state_manager.is_current_turn(session_id, turn_id):
            return
        self._transition_to_error(error_msg)

    def _handle_start_listening(self, session_id: int, turn_id: int) -> None:
        if not self._state_manager.is_current_turn(session_id, turn_id):
            return
        self._start_listening(session_id, turn_id)

    def _start_listening(
        self,
        session_id: int,
        turn_id: int,
        no_speech_timeout_s: float | None = None,
    ) -> None:
        self._stop_muted_auto_advance()
        self._stop_passive_monitor()
        prev_thread = self._active_mic_thread
        if prev_thread is not None and prev_thread.is_alive():
            self._mic_stop_event.set()
            prev_thread.join(timeout=1.0)

        with self._lock:
            if not self._state_manager.is_current_turn(session_id, turn_id):
                return
            if self._state_manager.state not in (
                AppState.SPEAKING,
                AppState.PAUSED,
                AppState.MATCHING,
            ):
                return
            self._mic_stop_event = threading.Event()
            stop_evt = self._mic_stop_event
            self._state_manager.transition_to(AppState.LISTENING, "Listening for checkpoint")
            self._state_manager.acquire_mic()
            sample_rate = self._config.sample_rate
            device_idx = self._config.input_device_index
            silence_ms = self._config.silence_timeout_ms
            max_dur_s = (
                max(self._config.max_utterance_seconds, no_speech_timeout_s + 2.0)
                if no_speech_timeout_s is not None
                else self._config.max_utterance_seconds
            )

        def mic_worker() -> None:
            try:
                samples, err = self._microphone.capture_utterance(
                    sample_rate=sample_rate,
                    device_index=device_idx,
                    silence_timeout_ms=silence_ms,
                    max_duration_s=max_dur_s,
                    stop_event=stop_evt,
                    on_level=self._callbacks.on_mic_level,
                    no_speech_timeout_s=no_speech_timeout_s,
                )
            except Exception as exc:
                samples, err = None, f"Microphone capture error: {exc}"
            finally:
                self._state_manager.release_mic()

            self._event_queue.put(("mic_captured", (session_id, turn_id, samples, err)))

        thread = threading.Thread(
            target=mic_worker, name=f"PaceWriteMic-{turn_id}", daemon=True
        )
        self._active_mic_thread = thread
        thread.start()

    def _handle_mic_captured(
        self,
        session_id: int,
        turn_id: int,
        samples: list[float] | None,
        mic_error: str | None,
    ) -> None:
        if not self._state_manager.is_current_turn(session_id, turn_id):
            return
        if self._state_manager.state != AppState.LISTENING:
            return

        if mic_error is not None:
            self._transition_to_error(mic_error)
            return

        self._emit_pause_timer_stopped()
        self._state_manager.transition_to(AppState.TRANSCRIBING, "Transcribing utterance")

        if not samples:
            self._state_manager.transition_to(AppState.MATCHING, "No audio captured")
            if self._config.auto_advance_after_pause and self._current_chunk is not None:
                self._auto_advance_current_chunk(session_id, turn_id)
            else:
                self._handle_no_recognition(session_id, turn_id, "No speech detected.")
            return

        lang = self._config.stt_language or "en"
        prompt = self._build_stt_prompt()
        try:
            stt_result = self._stt.transcribe(
                audio_samples=samples,
                sample_rate=self._config.sample_rate,
                language=lang,
                initial_prompt=prompt,
            )
        except Exception as exc:
            if self._state_manager.is_current_turn(session_id, turn_id):
                self._transition_to_error(f"Speech recognition failed: {exc}")
            return

        if not self._state_manager.is_current_turn(session_id, turn_id):
            return
        if self._state_manager.state != AppState.TRANSCRIBING:
            return

        self._state_manager.transition_to(AppState.MATCHING, "Evaluating transcript")
        if self._callbacks.on_transcript_received is not None:
            self._callbacks.on_transcript_received(stt_result)

        if stt_result.error:
            self._handle_no_recognition(
                session_id, turn_id, f"Recognition warning: {stt_result.error}"
            )
            return

        if not stt_result.has_text:
            self._handle_no_recognition(session_id, turn_id, "No recognizable speech.")
            return

        self._process_transcript(session_id, turn_id, stt_result.transcript)

    def _process_transcript(
        self, session_id: int, turn_id: int, transcript: str
    ) -> None:
        if not self._state_manager.is_current_turn(session_id, turn_id):
            return

        parsed = self._command_parser.parse(transcript)
        if parsed is not None:
            self._handle_voice_command(session_id, turn_id, parsed.command, parsed.argument)
            return

        chunk_len = self._current_chunk.word_count if self._current_chunk is not None else 4
        match_res = self._text_matcher.match(
            tokens=self._tokens,
            source_text=self._source_text,
            recognized_text=transcript,
            playback_cursor=self._progress.playback_cursor,
            confirmed_cursor=self._progress.confirmed_cursor,
            current_chunk_length=chunk_len,
        )

        if match_res.status != MatchStatus.MATCHED or match_res.best_candidate is None:
            self._handle_no_recognition(session_id, turn_id, match_res.message)
            return

        self._silent_retries = 0
        elapsed_s = self._consume_writing_elapsed()
        cand = match_res.best_candidate
        is_backward_interrupt = (
            self._current_chunk is not None
            and cand.start_word_index < self._current_chunk.start_word_index
        )
        snap = self._progress.apply_checkpoint(
            match_start=cand.start_word_index,
            match_end=cand.end_word_index,
            overlap_words=self._config.checkpoint_overlap_words,
        )
        if is_backward_interrupt:
            pace = self._adaptive.record_slowdown()
        elif snap.newly_confirmed_words > 0:
            pace = self._adaptive.record_checkpoint(snap.newly_confirmed_words, elapsed_s)
        else:
            pace = self._adaptive.record_checkpoint(0, elapsed_s)
        self._emit_progress(snap)
        self._emit_pace(pace)

        at_final_chunk = (
            self._current_chunk is not None
            and self._current_chunk.end_word_index >= len(self._tokens)
        )
        if self._progress.is_completed() or (
            snap.confirmed_cursor >= len(self._tokens) and at_final_chunk
        ):
            self._transition_to_completed()
            return

        self._speak_next_chunk(session_id, turn_id)

    def _handle_voice_command(
        self,
        session_id: int,
        turn_id: int,
        command: CommandType,
        argument: str | None,
    ) -> None:
        self._silent_retries = 0

        if command == CommandType.NEXT:
            elapsed_s = self._consume_writing_elapsed()
            if self._current_chunk is not None:
                chunk_words = self._current_chunk.word_count
                snap = self._progress.apply_manual_next(self._current_chunk.end_word_index)
                pace = self._adaptive.record_checkpoint(chunk_words, elapsed_s)
                self._emit_progress(snap)
                self._emit_pace(pace)
            if self._progress.is_completed():
                self._transition_to_completed()
            else:
                self._speak_next_chunk(session_id, turn_id)
            return

        if command == CommandType.REPEAT:
            if self._current_chunk is not None:
                self._progress.apply_repeat_from(self._current_chunk.start_word_index)
            self._speak_next_chunk(session_id, turn_id)
            return

        if command == CommandType.PAUSE:
            self._pause_writing_clock()
            self._state_manager.transition_to(AppState.PAUSED, "Voice command: Pause")
            if self._mic_enabled:
                self._start_paused_voice_listener()
            return

        if command == CommandType.RESUME:
            self._speak_next_chunk(session_id, turn_id)
            return

        if command == CommandType.SLOWER:
            with self._lock:
                self._tts_rate_wpm = max(80, self._tts_rate_wpm - 20)
            self._emit_status(f"Speech speed decreased to {self._tts_rate_wpm} WPM.")
            self._speak_next_chunk(session_id, turn_id)
            return

        if command == CommandType.FASTER:
            with self._lock:
                self._tts_rate_wpm = min(350, self._tts_rate_wpm + 20)
            self._emit_status(f"Speech speed increased to {self._tts_rate_wpm} WPM.")
            self._speak_next_chunk(session_id, turn_id)
            return

        if command == CommandType.REPEAT_FROM and argument:
            res = self._text_matcher.match(
                tokens=self._tokens,
                source_text=self._source_text,
                recognized_text=argument,
                playback_cursor=self._progress.playback_cursor,
                confirmed_cursor=self._progress.confirmed_cursor,
                search_window=(0, len(self._tokens)),
            )
            if res.status == MatchStatus.MATCHED and res.best_candidate is not None:
                snap = self._progress.apply_repeat_from(res.best_candidate.start_word_index)
                self._emit_progress(snap)
                self._speak_next_chunk(session_id, turn_id)
            else:
                self._handle_no_recognition(session_id, turn_id, res.message)
            return

        if command == CommandType.DONE_THROUGH and argument:
            chunk_len = (
                self._current_chunk.word_count if self._current_chunk is not None else 4
            )
            res = self._text_matcher.match(
                tokens=self._tokens,
                source_text=self._source_text,
                recognized_text=argument,
                playback_cursor=self._progress.playback_cursor,
                confirmed_cursor=self._progress.confirmed_cursor,
                current_chunk_length=chunk_len,
            )
            if res.status == MatchStatus.MATCHED and res.best_candidate is not None:
                elapsed_s = self._consume_writing_elapsed()
                snap = self._progress.apply_completed_through(
                    res.best_candidate.start_word_index,
                    res.best_candidate.end_word_index,
                )
                pace = self._adaptive.record_checkpoint(
                    snap.newly_confirmed_words, elapsed_s
                )
                self._emit_progress(snap)
                self._emit_pace(pace)
                if self._progress.is_completed():
                    self._transition_to_completed()
                else:
                    self._speak_next_chunk(session_id, turn_id)
            else:
                self._handle_no_recognition(session_id, turn_id, res.message)

    def _handle_confirm_manual_progress(
        self, session_id: int, turn_id: int, corrected_text: str | None
    ) -> None:
        if not self._state_manager.is_current_turn(session_id, turn_id):
            return

        cur = self._state_manager.state
        if cur in (AppState.SPEAKING, AppState.LISTENING, AppState.TRANSCRIBING):
            self._state_manager.transition_to(AppState.PAUSED, "Manual confirmation")

        cleaned = (corrected_text or "").strip()
        if cleaned:
            chunk_len = (
                self._current_chunk.word_count if self._current_chunk is not None else 4
            )
            res = self._text_matcher.match(
                tokens=self._tokens,
                source_text=self._source_text,
                recognized_text=cleaned,
                playback_cursor=self._progress.playback_cursor,
                confirmed_cursor=self._progress.confirmed_cursor,
                current_chunk_length=chunk_len,
            )
            if res.status != MatchStatus.MATCHED or res.best_candidate is None:
                self._emit_status(
                    f"{res.message} Edit the text or click Next/Confirm Chunk."
                )
                return

            elapsed_s = self._consume_writing_elapsed()
            cand = res.best_candidate
            is_backward_interrupt = (
                self._current_chunk is not None
                and cand.start_word_index < self._current_chunk.start_word_index
            )
            snap = self._progress.apply_checkpoint(
                match_start=cand.start_word_index,
                match_end=cand.end_word_index,
                overlap_words=self._config.checkpoint_overlap_words,
            )
            if is_backward_interrupt:
                pace = self._adaptive.record_slowdown()
            elif snap.newly_confirmed_words > 0:
                pace = self._adaptive.record_checkpoint(snap.newly_confirmed_words, elapsed_s)
            else:
                pace = self._adaptive.record_checkpoint(0, elapsed_s)
            self._emit_progress(snap)
            self._emit_pace(pace)

            at_final_chunk = (
                self._current_chunk is not None
                and self._current_chunk.end_word_index >= len(self._tokens)
            )
            if self._progress.is_completed() or (
                snap.confirmed_cursor >= len(self._tokens) and at_final_chunk
            ):
                self._transition_to_completed()
            else:
                self._speak_next_chunk(session_id, turn_id)
            return

        if self._current_chunk is None:
            return

        elapsed_s = self._consume_writing_elapsed()
        snap = self._progress.apply_completed_through(
            self._current_chunk.start_word_index,
            self._current_chunk.end_word_index,
        )
        pace = self._adaptive.record_checkpoint(snap.newly_confirmed_words, elapsed_s)
        self._emit_progress(snap)
        self._emit_pace(pace)
        if self._progress.is_completed():
            self._transition_to_completed()
        else:
            self._speak_next_chunk(session_id, turn_id)

    def _handle_no_recognition(
        self, session_id: int, turn_id: int, message: str
    ) -> None:
        self._emit_status(message)
        self._silent_retries += 1
        if self._silent_retries <= self._max_silent_retries:
            self._start_listening(session_id, turn_id)
        else:
            self._silent_retries = 0
            self._pause_writing_clock()
            self._state_manager.transition_to(
                AppState.PAUSED, "Waiting after unrecognized attempts"
            )
            if self._mic_enabled:
                self._start_paused_voice_listener()

    def _transition_to_completed(self) -> None:
        self._pause_writing_clock()
        cur = self._state_manager.state
        if cur in (AppState.LISTENING, AppState.TRANSCRIBING):
            self._state_manager.transition_to(AppState.PAUSED, "Completing session")
        if self._state_manager.can_transition(AppState.COMPLETED):
            self._state_manager.transition_to(AppState.COMPLETED, "Document completed")
        self._emit_status("Dictation completed.")

    def _transition_to_error(self, message: str) -> None:
        self._pause_writing_clock()
        self._state_manager.release_tts()
        self._state_manager.release_mic()
        if self._state_manager.can_transition(AppState.ERROR):
            self._state_manager.transition_to(AppState.ERROR, message)
        self._emit_error(message)

    def _resolve_voice_id(self) -> str:
        if self._config.tts_voice_id:
            return self._config.tts_voice_id
        voices = self._tts.list_voices()
        return voices[0].voice_id if voices else ""

    def _reset_writing_clock(self) -> None:
        self._writing_started_at = self._clock()
        self._accumulated_writing_s = 0.0

    def _pause_writing_clock(self) -> None:
        if self._writing_started_at is not None:
            self._accumulated_writing_s += max(
                0.0, self._clock() - self._writing_started_at
            )
            self._writing_started_at = None

    def _resume_writing_clock(self) -> None:
        if self._writing_started_at is None:
            self._writing_started_at = self._clock()

    def _consume_writing_elapsed(self) -> float:
        self._pause_writing_clock()
        elapsed = self._accumulated_writing_s
        self._accumulated_writing_s = 0.0
        return elapsed

    def _handle_state_transition(
        self, previous: AppState, current: AppState, reason: str
    ) -> None:
        if self._callbacks.on_state_changed is not None:
            self._callbacks.on_state_changed(previous, current, reason)

    def _emit_chunk(self, chunk: Chunk | None) -> None:
        if self._callbacks.on_chunk_changed is not None:
            self._callbacks.on_chunk_changed(chunk)

    def _emit_progress(self, snapshot: CursorSnapshot) -> None:
        if self._callbacks.on_progress_updated is not None:
            char_end = 0
            if snapshot.confirmed_cursor > 0 and self._tokens:
                idx = min(snapshot.confirmed_cursor - 1, len(self._tokens) - 1)
                char_end = self._tokens[idx].end_char
            enriched = replace(snapshot, confirmed_char_end=char_end)
            self._callbacks.on_progress_updated(enriched)

    def _start_passive_monitor(self) -> None:
        self._stop_passive_monitor()
        with self._lock:
            if self._mic_enabled or self._state_manager.state not in (
                AppState.PAUSED,
                AppState.LISTENING,
            ):
                return
            self._passive_stop_event = threading.Event()
            stop_evt = self._passive_stop_event
            sample_rate = self._config.sample_rate
            device_idx = self._config.input_device_index

        def monitor_worker() -> None:
            def notify() -> None:
                if not self._mic_enabled and self._callbacks.on_muted_speech_detected is not None:
                    self._callbacks.on_muted_speech_detected()

            self._microphone.monitor_voice_activity(
                sample_rate=sample_rate,
                device_index=device_idx,
                stop_event=stop_evt,
                on_speech_detected=notify,
            )

        t = threading.Thread(
            target=monitor_worker, name="PaceWritePassiveMicMonitor", daemon=True
        )
        self._passive_thread = t
        t.start()

    def _stop_passive_monitor(self) -> None:
        self._passive_stop_event.set()
        t = self._passive_thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=1.0)
        self._passive_thread = None

    def _drain_event_queue_locked(self) -> None:
        while True:
            try:
                item = self._event_queue.get_nowait()
                if item[0] == "shutdown":
                    self._event_queue.put(item)
                    break
            except queue.Empty:
                break

    def _compute_pause_duration_s(self, word_count: int) -> float:
        wpm = max(12.0, min(self._adaptive.smoothed_wpm, 80.0))
        return max(2.5, min((max(1, word_count) / wpm) * 60.0, 25.0))

    def _auto_advance_current_chunk(self, session_id: int, turn_id: int) -> None:
        if not self._state_manager.is_current_turn(session_id, turn_id):
            return
        if self._current_chunk is None:
            return
        self._consume_writing_elapsed()
        snap = self._progress.apply_completed_through(
            self._current_chunk.start_word_index,
            self._current_chunk.end_word_index,
        )
        self._emit_progress(snap)
        if self._progress.is_completed():
            self._transition_to_completed()
        else:
            self._speak_next_chunk(session_id, turn_id)

    def _build_stt_prompt(self) -> str | None:
        if self._current_chunk is None:
            return None
        if not self._tokens:
            return self._current_chunk.text
        win_start = max(
            0, self._current_chunk.start_word_index - self._config.search_lookback_words
        )
        win_end = min(len(self._tokens), self._current_chunk.end_word_index)
        if win_end <= win_start:
            return self._current_chunk.text
        start_c = self._tokens[win_start].start_char
        end_c = self._tokens[win_end - 1].end_char
        return self._source_text[start_c:end_c] or self._current_chunk.text

    def _start_paused_voice_listener(self) -> None:
        self._stop_paused_voice_listener()
        with self._lock:
            if not self._mic_enabled or self._state_manager.state != AppState.PAUSED:
                return
            self._paused_listener_stop = threading.Event()
            stop_evt = self._paused_listener_stop
            sample_rate = self._config.sample_rate
            device_idx = self._config.input_device_index
            lang = self._config.stt_language or "en"

        def paused_worker() -> None:
            while not stop_evt.is_set():
                if self._state_manager.state != AppState.PAUSED or not self._mic_enabled:
                    break
                t0 = time.monotonic()
                samples = self._microphone.listen_while_paused(
                    sample_rate=sample_rate,
                    device_index=device_idx,
                    stop_event=stop_evt,
                )
                elapsed = time.monotonic() - t0
                if stop_evt.is_set() or self._state_manager.state != AppState.PAUSED:
                    break
                if not samples:
                    if elapsed < 0.25:
                        break
                    continue
                if not self._stt.is_loaded():
                    continue
                try:
                    stt_res = self._stt.transcribe(
                        samples,
                        sample_rate,
                        language=lang,
                        initial_prompt="resume, start, start again",
                    )
                except Exception:
                    continue
                if stop_evt.is_set() or self._state_manager.state != AppState.PAUSED:
                    break
                transcript = (stt_res.transcript or "").strip()
                if not transcript:
                    continue
                parsed = self._command_parser.parse(transcript)
                norm = " ".join(normalize_speech_words(transcript))
                if (parsed is not None and parsed.command == CommandType.RESUME) or norm in {
                    "resume",
                    "start",
                    "start again",
                    "continue",
                    "go on",
                }:
                    self.resume()
                    break

        t = threading.Thread(
            target=paused_worker, name="PaceWritePausedListen", daemon=True
        )
        self._paused_listener_thread = t
        t.start()

    def _stop_paused_voice_listener(self) -> None:
        self._paused_listener_stop.set()
        t = self._paused_listener_thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=1.5)
        self._paused_listener_thread = None

    def _start_muted_auto_advance(
        self, session_id: int, turn_id: int, pause_s: float
    ) -> None:
        self._stop_muted_auto_advance()
        with self._lock:
            if not self._state_manager.is_current_turn(session_id, turn_id):
                return
            if self._state_manager.state in (AppState.SPEAKING, AppState.PAUSED):
                self._state_manager.transition_to(
                    AppState.LISTENING, "Timed writing pause (Mic Off)"
                )
            self._muted_timer_stop = threading.Event()
            stop_evt = self._muted_timer_stop

        self._start_passive_monitor()

        def wait_worker() -> None:
            interrupted = stop_evt.wait(timeout=pause_s)
            if not interrupted:
                self._event_queue.put(("muted_pause_completed", (session_id, turn_id)))

        t = threading.Thread(
            target=wait_worker, name=f"PaceWriteMutedWait-{turn_id}", daemon=True
        )
        self._muted_timer_thread = t
        t.start()

    def _stop_muted_auto_advance(self) -> None:
        self._muted_timer_stop.set()
        t = self._muted_timer_thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=1.0)
        self._muted_timer_thread = None

    def _handle_muted_pause_completed(self, session_id: int, turn_id: int) -> None:
        if not self._state_manager.is_current_turn(session_id, turn_id):
            return
        if self._state_manager.state != AppState.LISTENING:
            return
        self._stop_passive_monitor()
        self._emit_pause_timer_stopped()
        self._state_manager.transition_to(AppState.TRANSCRIBING, "Pause completed")
        self._state_manager.transition_to(AppState.MATCHING, "Auto-advancing chunk")
        self._auto_advance_current_chunk(session_id, turn_id)

    def _emit_pause_timer_started(
        self, start_char: int, end_char: int, duration_s: float
    ) -> None:
        if self._callbacks.on_pause_timer_started is not None:
            self._callbacks.on_pause_timer_started(start_char, end_char, duration_s)

    def _emit_pause_timer_stopped(self) -> None:
        if self._callbacks.on_pause_timer_stopped is not None:
            self._callbacks.on_pause_timer_stopped()

    def _emit_pace(self, pace: PaceUpdate) -> None:
        if self._callbacks.on_pace_updated is not None:
            self._callbacks.on_pace_updated(pace)

    def _emit_status(self, msg: str) -> None:
        if self._callbacks.on_status_message is not None:
            self._callbacks.on_status_message(msg)

    def _emit_error(self, msg: str) -> None:
        if self._callbacks.on_error is not None:
            self._callbacks.on_error(msg)
