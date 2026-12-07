"""Thread-safe Qt signal bridge between Backend ReadingEngine and PySide6 UI."""

from __future__ import annotations

import threading

from PySide6.QtCore import QObject, Signal

from config import PaceWriteConfig
from pacewrite_backend.audio.interfaces import MicrophoneBackend, STTBackend, TTSBackend
from pacewrite_backend.core.adaptive_controller import PaceUpdate
from pacewrite_backend.core.reading_engine import EngineCallbacks, ReadingEngine
from pacewrite_backend.models import AppState, Chunk, CursorSnapshot, STTResult, VoiceInfo
from pacewrite_backend.storage.settings_store import SettingsStore


class SessionBridge(QObject):
    """Wraps Backend callbacks into queued Qt signals and delegates user actions."""

    state_changed = Signal(str, str, str)  # prev_state, current_state, reason
    chunk_changed = Signal(object)  # Chunk | None
    progress_updated = Signal(object)  # CursorSnapshot
    transcript_received = Signal(object)  # STTResult
    pace_updated = Signal(object)  # PaceUpdate
    status_message = Signal(str)
    error_occurred = Signal(str)
    mic_level_changed = Signal(float)
    word_spoken = Signal(int, int)  # doc_start_char, doc_end_char
    muted_speech_detected = Signal()
    pause_timer_started = Signal(int, int, float)  # start_char, end_char, duration_s
    pause_timer_stopped = Signal()
    voices_loaded = Signal(list)  # list[VoiceInfo]
    config_changed = Signal(object)  # PaceWriteConfig

    def __init__(
        self,
        settings_store: SettingsStore,
        config: PaceWriteConfig,
        tts: TTSBackend,
        stt: STTBackend,
        microphone: MicrophoneBackend,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._settings_store = settings_store
        self._config = config.validated()
        self._tts = tts
        self._stt = stt
        self._microphone = microphone

        callbacks = EngineCallbacks(
            on_state_changed=self._on_state_changed,
            on_chunk_changed=self._on_chunk_changed,
            on_progress_updated=self._on_progress_updated,
            on_transcript_received=self._on_transcript_received,
            on_pace_updated=self._on_pace_updated,
            on_status_message=self._on_status_message,
            on_error=self._on_error,
            on_mic_level=self._on_mic_level,
            on_word_spoken=self._on_word_spoken,
            on_muted_speech_detected=self._on_muted_speech_detected,
            on_pause_timer_started=self._on_pause_timer_started,
            on_pause_timer_stopped=self._on_pause_timer_stopped,
        )
        self._engine = ReadingEngine(
            config=self._config,
            tts=self._tts,
            stt=self._stt,
            microphone=self._microphone,
            callbacks=callbacks,
        )

    @property
    def config(self) -> PaceWriteConfig:
        """Return the active validated configuration."""
        return self._config

    @property
    def engine_state(self) -> AppState:
        """Current ReadingEngine state."""
        return self._engine.state

    @property
    def mic_enabled(self) -> bool:
        """Whether automatic microphone checkpoint listening is enabled."""
        return self._engine.mic_enabled

    def set_mic_enabled(self, enabled: bool) -> None:
        """Toggle microphone listening On/Off."""
        self._engine.set_mic_enabled(enabled)

    def load_voices_async(self) -> None:
        """Query installed TTS voices off the GUI thread and emit voices_loaded."""
        def worker() -> None:
            try:
                voices = self._tts.list_voices()
            except Exception as exc:
                self.error_occurred.emit(f"Failed to enumerate voices: {exc}")
                voices = []
            self.voices_loaded.emit(voices)

        threading.Thread(target=worker, name="PaceWriteVoicesInit", daemon=True).start()

    def preload_stt_async(self) -> None:
        """Warm up offline STT (Whisper) and Kokoro TTS models in the background."""
        def worker() -> None:
            try:
                if not self._stt.is_loaded():
                    self._stt.load()
            except Exception as exc:
                # Non-fatal during preload; Start will surface clear error if still broken.
                self.status_message.emit(f"Speech model preload note: {exc}")

        def tts_worker() -> None:
            preload_fn = getattr(self._tts, "preload", None)
            if callable(preload_fn):
                try:
                    preload_fn()
                except Exception:
                    pass

        threading.Thread(target=worker, name="PaceWriteSTTPreload", daemon=True).start()
        threading.Thread(target=tts_worker, name="PaceWriteTTSPreload", daemon=True).start()

    def test_voice(self, voice_id: str, rate_wpm: int) -> None:
        """Preview the selected voice asynchronously when no session is active."""
        if self._engine.state not in (AppState.READY, AppState.COMPLETED, AppState.ERROR):
            self.status_message.emit("Stop or pause the session before testing voices.")
            return
        self.status_message.emit("Testing selected voice...")
        self._tts.speak(
            text="Pace — Adaptive Voice Dictation preview",
            voice_id=voice_id,
            rate_wpm=rate_wpm,
            on_finished=lambda _: self.status_message.emit("Voice preview finished."),
            on_error=lambda err: self.error_occurred.emit(err),
        )

    def start_session(self, text: str) -> bool:
        """Start dictation session on the supplied document text."""
        return self._engine.start(text)

    def pause_session(self) -> None:
        """Pause active dictation."""
        self._engine.pause()

    def resume_session(self) -> None:
        """Resume paused dictation."""
        self._engine.resume()

    def stop_session(self) -> None:
        """Stop dictation and return to READY."""
        self._engine.stop()

    def repeat_chunk(self) -> None:
        """Repeat the current chunk."""
        self._engine.repeat()

    def manual_next(self) -> None:
        """Skip forward to the next chunk without STT."""
        self._engine.manual_next()

    def trigger_manual_listen(self) -> None:
        """Retry listening via microphone for the active chunk."""
        self._engine.trigger_manual_listen()

    def confirm_manual_progress(self, corrected_text: str | None = None) -> None:
        """Confirm current chunk or submit corrected phrase to ReadingEngine."""
        self._engine.confirm_manual_progress(corrected_text)

    def set_voice(self, voice_id: str) -> None:
        """Persist and apply selected TTS voice."""
        self._config.tts_voice_id = voice_id
        self._engine.set_tts_voice_id(voice_id)
        self._persist_config()

    def set_speech_rate(self, rate_wpm: int) -> None:
        """Persist and apply TTS speech rate."""
        self._config.tts_rate_wpm = rate_wpm
        self._engine.set_tts_rate_wpm(rate_wpm)
        self._persist_config()

    def set_speak_punctuation(self, enabled: bool) -> None:
        """Persist and apply whether punctuation/symbols are read aloud."""
        self._config.speak_punctuation = bool(enabled)
        self._engine.set_speak_punctuation(bool(enabled))
        self._persist_config()

    def set_adaptive_chunking(self, enabled: bool, fixed_chunk_size: int) -> None:
        """Persist and apply adaptive vs fixed chunk sizing."""
        self._config.adaptive_chunking = enabled
        self._config.fixed_chunk_size = fixed_chunk_size
        self._engine.set_adaptive_chunking(enabled, fixed_chunk_size)
        self._persist_config()

    def save_config(self, updated: PaceWriteConfig) -> None:
        """Validate, persist, and apply full configuration settings."""
        try:
            saved = self._settings_store.save(updated)
        except Exception as exc:
            self.error_occurred.emit(str(exc))
            return
        self._config = saved
        self._engine.update_config(saved)
        self.config_changed.emit(saved)
        self.status_message.emit("Settings saved locally.")

    def shutdown(self) -> None:
        """Cleanly shut down ReadingEngine and audio backends."""
        self._engine.shutdown()

    def _persist_config(self) -> None:
        try:
            self._config = self._settings_store.save(self._config)
        except Exception as exc:
            self.error_occurred.emit(f"Failed to save settings: {exc}")

    # Backend thread callbacks -> Qt signals (automatically queued across threads).
    def _on_state_changed(self, prev: AppState, cur: AppState, reason: str) -> None:
        self.state_changed.emit(prev.value, cur.value, reason)

    def _on_chunk_changed(self, chunk: Chunk | None) -> None:
        self.chunk_changed.emit(chunk)

    def _on_progress_updated(self, snapshot: CursorSnapshot) -> None:
        self.progress_updated.emit(snapshot)

    def _on_transcript_received(self, result: STTResult) -> None:
        self.transcript_received.emit(result)

    def _on_pace_updated(self, pace: PaceUpdate) -> None:
        self.pace_updated.emit(pace)

    def _on_status_message(self, message: str) -> None:
        self.status_message.emit(message)

    def _on_error(self, message: str) -> None:
        self.error_occurred.emit(message)

    def _on_mic_level(self, level: float) -> None:
        self.mic_level_changed.emit(float(level))

    def _on_word_spoken(self, start_char: int, end_char: int) -> None:
        self.word_spoken.emit(int(start_char), int(end_char))

    def _on_muted_speech_detected(self) -> None:
        self.muted_speech_detected.emit()

    def _on_pause_timer_started(
        self, start_char: int, end_char: int, duration_s: float
    ) -> None:
        self.pause_timer_started.emit(int(start_char), int(end_char), float(duration_s))

    def _on_pause_timer_stopped(self) -> None:
        self.pause_timer_stopped.emit()
