"""PySide6 + Backend integration and UI responsiveness tests using mocked audio."""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Callable, Sequence

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from config import PaceWriteConfig
from pacewrite_backend.audio.interfaces import (
    AudioDeviceInfo,
    MicrophoneBackend,
    STTBackend,
    TTSBackend,
)
from pacewrite_backend.models import AppState, STTResult, VoiceInfo
from pacewrite_backend.storage.settings_store import SettingsStore
from pacewrite_frontend.bridge import SessionBridge
from pacewrite_frontend.ui.main_window import MainWindow
from pacewrite_frontend.ui.settings_dialog import SettingsDialog


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app  # type: ignore[return-value]


class FakeTTS(TTSBackend):
    def __init__(self) -> None:
        self.spoken: list[str] = []
        self._speaking = False
        self.mic_ref: "FakeMic | None" = None

    def list_voices(self) -> list[VoiceInfo]:
        return [VoiceInfo("v-en", "Microsoft David Desktop", ["en-US"])]

    def speak(
        self,
        text: str,
        voice_id: str,
        rate_wpm: int,
        on_finished: Callable[[bool], None],
        on_error: Callable[[str], None],
        on_word: Callable[[int, int], None] | None = None,
    ) -> None:
        assert self.mic_ref is None or not self.mic_ref.listening
        self._speaking = True
        self.spoken.append(text)

        def done() -> None:
            if on_word is not None and text:
                first_word = text.split()[0]
                on_word(0, len(first_word))
            self._speaking = False
            on_finished(False)

        threading.Thread(target=done, daemon=True).start()

    def stop(self) -> None:
        self._speaking = False

    def shutdown(self) -> None:
        self.stop()


class FakeMic(MicrophoneBackend):
    def __init__(
        self,
        responses: list[tuple[list[float] | None, str | None]] | None = None,
        emit_muted_speech: bool = False,
    ) -> None:
        self.responses = list(responses or [])
        self.listening = False
        self.hold_gate: threading.Event | None = None
        self.tts_ref: FakeTTS | None = None
        self.emit_muted_speech = emit_muted_speech

    def list_input_devices(self) -> list[AudioDeviceInfo]:
        return [AudioDeviceInfo(0, "Mock Mic", 1, 16000.0)]

    def capture_utterance(
        self,
        sample_rate: int,
        device_index: int | None,
        silence_timeout_ms: int,
        max_duration_s: float,
        stop_event: threading.Event,
        on_level: Callable[[float], None] | None = None,
        no_speech_timeout_s: float | None = None,
    ) -> tuple[list[float] | None, str | None]:
        assert self.tts_ref is None or not self.tts_ref._speaking
        self.listening = True
        try:
            if on_level is not None:
                on_level(0.5)
            if self.hold_gate is not None:
                while not self.hold_gate.is_set() and not stop_event.is_set():
                    time.sleep(0.01)
            if stop_event.is_set():
                return None, None
            if self.responses:
                return self.responses.pop(0)
            return [0.2] * 160, None
        finally:
            self.listening = False

    def monitor_voice_activity(
        self,
        sample_rate: int,
        device_index: int | None,
        stop_event: threading.Event,
        on_speech_detected: Callable[[], None],
    ) -> None:
        if self.emit_muted_speech and not stop_event.is_set():
            on_speech_detected()
        stop_event.wait(timeout=1.0)


class FakeSTT(STTBackend):
    def __init__(
        self,
        results: list[STTResult] | None = None,
        loaded: bool = True,
        load_delay_s: float = 0.0,
        transcribe_delay_s: float = 0.0,
    ) -> None:
        self._loaded = loaded
        self.results = list(results or [])
        self.load_delay_s = load_delay_s
        self.transcribe_delay_s = transcribe_delay_s
        self.in_load = threading.Event()
        self.in_transcribe = threading.Event()

    def load(self) -> None:
        self.in_load.set()
        if self.load_delay_s > 0:
            time.sleep(self.load_delay_s)
        self._loaded = True

    def is_loaded(self) -> bool:
        return self._loaded

    def transcribe(
        self,
        audio_samples: Sequence[float],
        sample_rate: int,
        language: str | None = None,
        initial_prompt: str | None = None,
    ) -> STTResult:
        self.in_transcribe.set()
        if self.transcribe_delay_s > 0:
            time.sleep(self.transcribe_delay_s)
        if self.results:
            return self.results.pop(0)
        return STTResult(transcript="")

    def unload(self) -> None:
        self._loaded = False


def _pump_until(app: QApplication, predicate: Callable[[], bool], timeout: float = 3.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("Timed out waiting for Qt UI condition")


def test_two_page_flow_word_coloring_and_drag_back_to_most_recent_word(
    qapp: QApplication, tmp_path: Path
) -> None:
    store = SettingsStore(tmp_path / "settings.json")
    cfg = PaceWriteConfig(
        initial_chunk_size=4,
        post_tts_settle_ms=0,
        checkpoint_overlap_words=1,
    )
    tts = FakeTTS()
    mic = FakeMic(responses=[([0.2] * 160, None)])
    tts.mic_ref = mic
    mic.tts_ref = tts
    stt = FakeSTT(
        results=[STTResult(transcript="totally wrong words", language="en")],
        loaded=True,
    )

    bridge = SessionBridge(store, cfg, tts, stt, mic)
    window = MainWindow(bridge)
    try:
        assert window.stack.currentIndex() == 0
        assert "hmm" in window.voice_guide_label.text()
        assert "wait" in window.voice_guide_label.text()

        doc = "Hi, I am writing the paragraph."
        QApplication.clipboard().setText(doc)
        window.input_editor.paste_button.click()
        assert "Pasted" in window.input_editor.paste_status_label.text()
        assert "6 words" in window.input_editor.paste_status_label.text()
        assert window.input_editor.document_text() == doc
        window.start_button.click()

        # Switched to reading page; words were colored during TTS playback.
        _pump_until(qapp, lambda: bridge.engine_state == AppState.PAUSED, timeout=4.0)
        assert window.stack.currentIndex() == 1
        assert len(window.reading_view.editor.extraSelections()) >= 1
        assert "0 / 6 words" in window.progress_label.text()

        # User corrects transcript to "I am" -> drags back to most recent word "am" ("am writing...")
        window.transcript_input.setText("I am")
        window.confirm_button.click()
        _pump_until(
            qapp,
            lambda: "3 / 6 words" in window.progress_label.text()
            and len(tts.spoken) >= 2,
        )
        assert tts.spoken[-1] == "am writing the paragraph."

        # User confirms active chunk -> completes document
        window.confirm_chunk_button.click()
        _pump_until(qapp, lambda: window.state_badge.text() == "Completed")
        assert "6 / 6 words (100%)" in window.progress_label.text()

        # Back button at top-left returns cleanly to Page 1 with content preserved
        window.back_button.click()
        _pump_until(qapp, lambda: window.stack.currentIndex() == 0)
        assert window.input_editor.document_text() == doc
    finally:
        window.close()


def test_pause_resume_mic_off_popup_dismiss_and_settings_persistence(
    qapp: QApplication, tmp_path: Path
) -> None:
    store = SettingsStore(tmp_path / "settings.json")
    cfg = PaceWriteConfig(initial_chunk_size=4, post_tts_settle_ms=0)
    tts = FakeTTS()
    mic = FakeMic(emit_muted_speech=True)
    mic.hold_gate = threading.Event()
    tts.mic_ref = mic
    mic.tts_ref = tts
    stt = FakeSTT(loaded=True)

    bridge = SessionBridge(store, cfg, tts, stt, mic)
    window = MainWindow(bridge)
    window.show()
    # Shorten popup auto-dismiss timer for fast test verification.
    window._popup_timer.setInterval(120)
    try:
        window.input_editor.set_document_text("One two three four. Five six seven eight.")
        window.start_button.click()
        _pump_until(qapp, lambda: window.state_badge.text() == "Listening")

        # Pause & Resume via single Pause/Resume button
        window.pause_resume_button.click()
        _pump_until(qapp, lambda: window.state_badge.text() == "Paused")
        assert window.pause_resume_button.text() == "Resume / Start"
        assert "Your speed is" in window.personal_speed_label.text()
        assert "words per min" in window.personal_speed_label.text()

        window.pause_resume_button.click()
        _pump_until(qapp, lambda: window.state_badge.text() == "Listening")
        assert window.pause_resume_button.text() == "Pause"

        # Toggle Mic Off -> passive speech triggers light popup; auto-dismisses after timer
        window.mic_toggle_button.click()
        assert window.mic_toggle_button.text() == "Mic: Off"
        _pump_until(qapp, lambda: window.muted_popup.isVisible())
        assert "Are you saying something?" in window.muted_popup_label.text()
        _pump_until(qapp, lambda: not window.muted_popup.isVisible(), timeout=2.0)

        # Trigger again and verify cross (×) button dismisses immediately
        bridge.muted_speech_detected.emit()
        _pump_until(qapp, lambda: window.muted_popup.isVisible())
        window.popup_close_button.click()
        assert not window.muted_popup.isVisible()

        # Repeat and Next buttons
        window.mic_toggle_button.click()
        assert window.mic_toggle_button.text() == "Mic: On"
        window.repeat_button.click()
        _pump_until(qapp, lambda: len(tts.spoken) >= 2 and window.state_badge.text() == "Listening")
        window.next_button.click()
        _pump_until(qapp, lambda: len(tts.spoken) >= 3 and window.state_badge.text() == "Listening")

        # Settings persistence via SettingsDialog
        dlg = SettingsDialog(bridge.config, voices=tts.list_voices(), parent=window)
        dlg.adaptive_checkbox.setChecked(False)
        dlg.fixed_chunk_spin.setValue(6)
        dlg.rate_spin.setValue(190)
        dlg.match_threshold_spin.setValue(82.0)
        bridge.save_config(dlg.build_updated_config())

        reloaded = store.load()
        assert reloaded.adaptive_chunking is False
        assert reloaded.fixed_chunk_size == 6
        assert reloaded.tts_rate_wpm == 190
        assert reloaded.match_threshold == 82.0
    finally:
        if mic.hold_gate is not None:
            mic.hold_gate.set()
        window.close()


def test_gui_remains_responsive_during_model_load_and_stt_transcription(
    qapp: QApplication, tmp_path: Path
) -> None:
    store = SettingsStore(tmp_path / "settings.json")
    cfg = PaceWriteConfig(
        initial_chunk_size=4,
        post_tts_settle_ms=0,
        checkpoint_overlap_words=None,
    )
    tts = FakeTTS()
    mic = FakeMic(responses=[([0.2] * 160, None), ([0.2] * 160, None)])
    tts.mic_ref = mic
    mic.tts_ref = tts
    stt = FakeSTT(
        results=[
            STTResult(transcript="I am", language="en"),
            STTResult(transcript="the paragraph", language="en"),
        ],
        loaded=False,
        load_delay_s=0.25,
        transcribe_delay_s=0.25,
    )

    bridge = SessionBridge(store, cfg, tts, stt, mic)
    window = MainWindow(bridge)

    ticks = 0
    timer = QTimer()
    timer.setInterval(15)

    def inc() -> None:
        nonlocal ticks
        ticks += 1

    timer.timeout.connect(inc)

    try:
        timer.start()
        window.input_editor.set_document_text("Hi, I am writing the paragraph.")
        window.start_button.click()

        _pump_until(qapp, lambda: stt.in_load.is_set())
        ticks_before_load = ticks
        _pump_until(
            qapp,
            lambda: window.state_badge.text()
            in ("Speaking", "Listening", "Processing...", "Completed"),
        )
        assert ticks - ticks_before_load >= 5

        _pump_until(qapp, lambda: stt.in_transcribe.is_set())
        ticks_before_stt = ticks
        _pump_until(qapp, lambda: window.state_badge.text() == "Completed", timeout=4.0)
        assert ticks - ticks_before_stt >= 5
    finally:
        timer.stop()
        window.close()


def test_green_countdown_recolors_letter_by_letter_and_back_stops(
    qapp: QApplication, tmp_path: Path
) -> None:
    store = SettingsStore(tmp_path / "settings_countdown.json")
    cfg = PaceWriteConfig(initial_chunk_size=4)
    tts = FakeTTS()
    mic = FakeMic()
    gate = threading.Event()
    mic.hold_gate = gate
    stt = FakeSTT(loaded=True)
    bridge = SessionBridge(store, cfg, tts, stt, mic)
    window = MainWindow(bridge)
    try:
        doc = "Alpha beta gamma delta."
        QApplication.clipboard().setText(doc)
        window.input_editor.paste_button.click()
        assert "Pasted" in window.input_editor.paste_status_label.text()
        window.start_button.click()
        # Wait until FakeTTS finishes and engine enters LISTENING, triggering bridge pause_timer_started.
        _pump_until(
            qapp,
            lambda: bridge.engine_state == AppState.LISTENING
            and window.reading_view._countdown_range is not None,
            timeout=2.0,
        )

        # Run a short countdown to verify letter-by-letter progression within timeout.
        window.reading_view.start_green_countdown(0, 10, 0.2)
        assert window.reading_view._countdown_range == (0, 10)
        assert window.reading_view._green_countdown_span == (0, 0)
        _pump_until(
            qapp,
            lambda: window.reading_view._green_countdown_span is not None
            and window.reading_view._green_countdown_span[1] >= 5
            and len(window.reading_view.editor.extraSelections()) > 0,
            timeout=1.5,
        )

        window.back_button.click()
        _pump_until(qapp, lambda: window.stack.currentIndex() == 0)
        assert window.reading_view._green_countdown_span is None
        assert tts._speaking is False
    finally:
        gate.set()
        window.close()


def test_speak_punctuation_checkbox_and_voice_options_persist(
    qapp: QApplication, tmp_path: Path
) -> None:
    class MultiVoiceFakeTTS(FakeTTS):
        def list_voices(self) -> list[VoiceInfo]:
            return [
                VoiceInfo("kokoro:af_heart", "Kokoro Heart (Female, US)", ["en-US"]),
                VoiceInfo("kokoro:am_michael", "Kokoro Michael (Male, US - Smooth)", ["en-US"]),
                VoiceInfo("v-en", "Microsoft Mark", ["en-US"]),
            ]

    settings_path = tmp_path / "settings_ui_opts.json"
    store = SettingsStore(settings_path)
    cfg = PaceWriteConfig()
    tts = MultiVoiceFakeTTS()
    mic = FakeMic()
    stt = FakeSTT(loaded=True)
    bridge = SessionBridge(store, cfg, tts, stt, mic)
    window = MainWindow(bridge)
    try:
        _pump_until(qapp, lambda: window.voice_combo.count() == 3)
        labels = [window.voice_combo.itemText(i) for i in range(window.voice_combo.count())]
        assert any("Female" in x for x in labels)
        assert any("Male" in x for x in labels)

        assert window.speak_punctuation_checkbox.isChecked() is False
        window.speak_punctuation_checkbox.setChecked(True)
        qapp.processEvents()
        assert bridge.config.speak_punctuation is True

        # Selecting male voice + punctuation persists on disk cleanly.
        idx_male = window.voice_combo.findData("kokoro:am_michael")
        assert idx_male >= 0
        window.voice_combo.setCurrentIndex(idx_male)
        qapp.processEvents()
        reloaded = store.load()
        assert reloaded.speak_punctuation is True
        assert reloaded.tts_voice_id == "kokoro:am_michael"

        # Verify PACE branding, clean prompt text, and crisp voice preview without punctuation words.
        assert window.windowTitle().startswith("PACE")
        assert window.brand_title_label.text() == "PACE"

        # Preview voice speaks only the clean PACE preview phrase regardless of punctuation mode.
        window.test_voice_button.click()
        _pump_until(qapp, lambda: len(tts.spoken) >= 1)
        assert tts.spoken[-1] == "Pace — Adaptive Voice Dictation preview"
        assert "comma" not in tts.spoken[-1]
        assert "full stop" not in tts.spoken[-1]
    finally:
        window.close()
