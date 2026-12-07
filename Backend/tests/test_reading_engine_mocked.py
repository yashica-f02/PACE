"""End-to-end mocked tests for ReadingEngine session orchestration."""

from __future__ import annotations

import threading
import time
from typing import Callable, Sequence

import pytest

from config import PaceWriteConfig
from pacewrite_backend.audio.interfaces import (
    AudioDeviceInfo,
    MicrophoneBackend,
    STTBackend,
    TTSBackend,
)
from pacewrite_backend.core.adaptive_controller import PaceUpdate
from pacewrite_backend.core.reading_engine import EngineCallbacks, ReadingEngine
from pacewrite_backend.models import AppState, Chunk, CursorSnapshot, STTResult, VoiceInfo


class FakeClock:
    def __init__(self, initial: float = 100.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class ScriptedTTS(TTSBackend):
    def __init__(
        self,
        voices: list[VoiceInfo] | None = None,
        overlap_tracker: list[str] | None = None,
        mic_ref: "ScriptedMic | None" = None,
    ) -> None:
        self.voices = (
            [VoiceInfo("v1", "Mock Voice", ["en-US"])] if voices is None else voices
        )
        self.spoken_texts: list[str] = []
        self.overlap_tracker = overlap_tracker
        self.mic_ref = mic_ref
        self.is_speaking = False
        self.speak_event = threading.Event()
        self.hold_event: threading.Event | None = None

    def list_voices(self) -> list[VoiceInfo]:
        return list(self.voices)

    def speak(
        self,
        text: str,
        voice_id: str,
        rate_wpm: int,
        on_finished: Callable[[bool], None],
        on_error: Callable[[str], None],
        on_word: Callable[[int, int], None] | None = None,
    ) -> None:
        if self.mic_ref is not None and self.mic_ref.is_listening:
            raise AssertionError("TTS started while microphone was still active!")
        self.is_speaking = True
        if self.overlap_tracker is not None:
            self.overlap_tracker.append(f"TTS_START:{text}")
        self.spoken_texts.append(text)
        self.speak_event.set()

        def worker() -> None:
            interrupted = False
            if self.hold_event is not None:
                self.hold_event.wait(timeout=2.0)
                interrupted = not self.is_speaking
            self.is_speaking = False
            if self.overlap_tracker is not None:
                self.overlap_tracker.append(f"TTS_END:{text}")
            on_finished(interrupted)

        threading.Thread(target=worker, daemon=True).start()

    def stop(self) -> None:
        self.is_speaking = False
        if self.hold_event is not None:
            self.hold_event.set()

    def shutdown(self) -> None:
        self.stop()


class ScriptedMic(MicrophoneBackend):
    def __init__(
        self,
        responses: list[tuple[list[float] | None, str | None]] | None = None,
        tts_ref: ScriptedTTS | None = None,
        overlap_tracker: list[str] | None = None,
        clock: FakeClock | None = None,
        advance_per_capture_s: float = 0.0,
    ) -> None:
        self.responses = list(responses or [])
        self.tts_ref = tts_ref
        self.overlap_tracker = overlap_tracker
        self.clock = clock
        self.advance_per_capture_s = advance_per_capture_s
        self.is_listening = False
        self.listening_started = threading.Event()
        self.release_gate: threading.Event | None = None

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
        self.last_no_speech_timeout_s = no_speech_timeout_s
        if self.tts_ref is not None and self.tts_ref.is_speaking:
            raise AssertionError("Microphone opened while TTS was still active!")
        self.is_listening = True
        if self.overlap_tracker is not None:
            self.overlap_tracker.append("MIC_START")
        self.listening_started.set()
        try:
            if self.release_gate is not None:
                while not self.release_gate.is_set() and not stop_event.is_set():
                    time.sleep(0.01)
            if stop_event.is_set():
                return None, None
            if self.clock is not None and self.advance_per_capture_s > 0:
                self.clock.advance(self.advance_per_capture_s)
            if self.responses:
                return self.responses.pop(0)
            return [0.1] * 160, None
        finally:
            self.is_listening = False
            if self.overlap_tracker is not None:
                self.overlap_tracker.append("MIC_END")


class ScriptedSTT(STTBackend):
    def __init__(
        self,
        results: list[STTResult] | None = None,
        loaded: bool = False,
        load_error: Exception | None = None,
    ) -> None:
        self._loaded = loaded
        self.load_error = load_error
        self.results = list(results or [])
        self.calls = 0
        self.in_transcribe = threading.Event()
        self.transcribe_gate: threading.Event | None = None

    def load(self) -> None:
        if self.load_error is not None:
            raise self.load_error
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
        self.calls += 1
        self.in_transcribe.set()
        if self.transcribe_gate is not None:
            self.transcribe_gate.wait(timeout=2.0)
        if self.results:
            return self.results.pop(0)
        return STTResult(transcript="")

    def unload(self) -> None:
        self._loaded = False


def _wait_until(predicate: Callable[[], bool], timeout: float = 3.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("Timed out waiting for condition")


def test_full_dictation_flow_and_non_overlapping_tts_mic() -> None:
    clock = FakeClock()
    timeline: list[str] = []
    states: list[AppState] = []
    paces: list[PaceUpdate] = []
    snapshots: list[CursorSnapshot] = []

    tts = ScriptedTTS(overlap_tracker=timeline)
    mic = ScriptedMic(
        responses=[([0.2] * 320, None), ([0.2] * 320, None)],
        tts_ref=tts,
        overlap_tracker=timeline,
        clock=clock,
        advance_per_capture_s=6.0,
    )
    tts.mic_ref = mic
    stt = ScriptedSTT(
        results=[
            STTResult(transcript="I am", language="en", confidence=0.95),
            STTResult(transcript="the paragraph", language="en", confidence=0.96),
        ],
        loaded=False,
    )

    cfg = PaceWriteConfig(
        initial_chunk_size=4,
        post_tts_settle_ms=0,
        initial_wpm=30.0,
        checkpoint_overlap_words=None,
    )
    engine = ReadingEngine(
        config=cfg,
        tts=tts,
        stt=stt,
        microphone=mic,
        callbacks=EngineCallbacks(
            on_state_changed=lambda _, cur, __: states.append(cur),
            on_progress_updated=snapshots.append,
            on_pace_updated=paces.append,
        ),
        clock=clock,
    )

    try:
        assert engine.start("Hi, I am writing the paragraph.") is True
        _wait_until(lambda: engine.state == AppState.COMPLETED)

        # Full state sequence verified.
        assert states == [
            AppState.LOADING,
            AppState.SPEAKING,
            AppState.LISTENING,
            AppState.TRANSCRIBING,
            AppState.MATCHING,
            AppState.SPEAKING,
            AppState.LISTENING,
            AppState.TRANSCRIBING,
            AppState.MATCHING,
            AppState.COMPLETED,
        ]
        # Chunk 0 includes the 6-word sentence (within target+2); after "I am", Chunk 1 resumes at "I am writing..."
        assert tts.spoken_texts == [
            "Hi, I am writing the paragraph.",
            "I am writing the paragraph.",
        ]
        assert engine.progress.confirmed_cursor == 6
        # WPM updated accurately using newly_confirmed_words (3 words in 6s => 30 WPM, then 3 words in 6s => 30 WPM)
        assert len(paces) == 2
        assert paces[0].instant_wpm == pytest.approx(30.0)
        assert paces[1].instant_wpm == pytest.approx(30.0)

        # Verify strict alternation: TTS_START/TTS_END never overlaps MIC_START/MIC_END
        active_tts = False
        active_mic = False
        for ev in timeline:
            if ev.startswith("TTS_START"):
                assert not active_mic and not active_tts
                active_tts = True
            elif ev.startswith("TTS_END"):
                active_tts = False
            elif ev == "MIC_START":
                assert not active_tts and not active_mic
                active_mic = True
            elif ev == "MIC_END":
                active_mic = False
    finally:
        engine.shutdown()


def test_pause_resume_repeat_and_manual_next() -> None:
    clock = FakeClock()
    tts = ScriptedTTS()
    mic = ScriptedMic(tts_ref=tts, clock=clock)
    mic.release_gate = threading.Event()  # Hold mic open until released
    stt = ScriptedSTT(loaded=True)

    cfg = PaceWriteConfig(initial_chunk_size=4, post_tts_settle_ms=0)
    engine = ReadingEngine(cfg, tts, stt, mic, clock=clock)

    try:
        assert engine.start("One two three four. Five six seven eight.") is True
        _wait_until(lambda: engine.state == AppState.LISTENING)
        assert tts.spoken_texts == ["One two three four."]

        # Pause while listening (advance clock while paused; paused time must not count).
        engine.pause()
        _wait_until(lambda: engine.state == AppState.PAUSED)
        clock.advance(60.0)

        # Repeat current chunk from PAUSED
        engine.repeat()
        _wait_until(lambda: engine.state == AppState.LISTENING)
        assert tts.spoken_texts == ["One two three four.", "One two three four."]
        assert engine.progress.confirmed_cursor == 0

        # Manual Next advances to second chunk and reaches COMPLETED on next Manual Next
        engine.manual_next()
        _wait_until(lambda: len(tts.spoken_texts) == 3 and engine.state == AppState.LISTENING)
        assert tts.spoken_texts[2] == "Five six seven eight."
        assert engine.progress.confirmed_cursor == 0  # Manual skip doesn't fake confirmed WPM

        engine.manual_next()
        _wait_until(lambda: engine.state == AppState.COMPLETED)
    finally:
        if mic.release_gate is not None:
            mic.release_gate.set()
        engine.shutdown()


def test_stale_stt_result_is_discarded_after_stop_or_pause() -> None:
    tts = ScriptedTTS()
    mic = ScriptedMic(responses=[([0.3] * 160, None)], tts_ref=tts)
    stt = ScriptedSTT(
        results=[STTResult(transcript="I am", language="en", confidence=0.9)],
        loaded=True,
    )
    stt.transcribe_gate = threading.Event()

    engine = ReadingEngine(
        PaceWriteConfig(post_tts_settle_ms=0),
        tts=tts,
        stt=stt,
        microphone=mic,
    )

    try:
        assert engine.start("Hi, I am writing the paragraph.") is True
        _wait_until(lambda: stt.in_transcribe.is_set())
        assert engine.state == AppState.TRANSCRIBING

        # User pauses while STT is still busy transcribing.
        engine.pause()
        _wait_until(lambda: engine.state == AppState.PAUSED)

        # Now let the slow STT return its old transcript.
        stt.transcribe_gate.set()
        time.sleep(0.1)

        # Stale result MUST NOT change state out of PAUSED or advance confirmed_cursor.
        assert engine.state == AppState.PAUSED
        assert engine.progress.confirmed_cursor == 0
        assert engine.progress.resume_cursor == 0
    finally:
        if stt.transcribe_gate is not None:
            stt.transcribe_gate.set()
        engine.shutdown()


def test_errors_and_unrecognized_speech_never_advance_progress() -> None:
    errors: list[str] = []
    tts_no_voice = ScriptedTTS(voices=[])
    mic = ScriptedMic()
    stt = ScriptedSTT(loaded=True)
    engine = ReadingEngine(
        PaceWriteConfig(post_tts_settle_ms=0),
        tts=tts_no_voice,
        stt=stt,
        microphone=mic,
        callbacks=EngineCallbacks(on_error=errors.append),
    )
    try:
        # Empty input rejected cleanly.
        assert engine.start("   ") is False
        assert engine.state == AppState.READY

        # Missing TTS voices transitions to ERROR.
        assert engine.start("Hello world.") is False
        assert engine.state == AppState.ERROR
        assert any("No Windows TTS voices" in e for e in errors)
    finally:
        engine.shutdown()

    # STT load error -> ERROR state
    errors.clear()
    engine2 = ReadingEngine(
        PaceWriteConfig(post_tts_settle_ms=0),
        tts=ScriptedTTS(),
        stt=ScriptedSTT(loaded=False, load_error=RuntimeError("corrupt model")),
        microphone=ScriptedMic(),
        callbacks=EngineCallbacks(on_error=errors.append),
    )
    try:
        assert engine2.start("Hello world.") is True
        _wait_until(lambda: engine2.state == AppState.ERROR)
        assert any("Failed to load speech model" in e for e in errors)
    finally:
        engine2.shutdown()

    # Unrecognized speech retries then pauses WITHOUT advancing cursors
    engine3 = ReadingEngine(
        PaceWriteConfig(post_tts_settle_ms=0),
        tts=ScriptedTTS(),
        stt=ScriptedSTT(
            results=[
                STTResult(transcript=""),
                STTResult(transcript="random gibberish"),
            ],
            loaded=True,
        ),
        microphone=ScriptedMic(
            responses=[([0.1] * 160, None), ([0.1] * 160, None)]
        ),
        max_silent_retries=1,
    )
    try:
        assert engine3.start("Hi, I am writing.") is True
        _wait_until(lambda: engine3.state == AppState.PAUSED)
        assert engine3.progress.confirmed_cursor == 0
        assert engine3.progress.resume_cursor == 0
    finally:
        engine3.shutdown()


def test_voice_commands_inside_reading_engine() -> None:
    clock = FakeClock()
    tts = ScriptedTTS()
    mic = ScriptedMic(
        responses=[
            ([0.2] * 160, None),  # "Slower" -> slower
            ([0.2] * 160, None),  # "Done through writing" -> completed-through
            ([0.2] * 160, None),  # "Next" -> next
        ],
        tts_ref=tts,
        clock=clock,
        advance_per_capture_s=4.0,
    )
    stt = ScriptedSTT(
        results=[
            STTResult(transcript="Slower"),
            STTResult(transcript="Done through writing"),
            STTResult(transcript="Next"),
        ],
        loaded=True,
    )
    cfg = PaceWriteConfig(initial_chunk_size=4, post_tts_settle_ms=0, tts_rate_wpm=160)
    engine = ReadingEngine(cfg, tts, stt, mic, clock=clock)
    try:
        doc = "Hi, I am writing this very clear sample document."
        assert engine.start(doc) is True
        _wait_until(lambda: engine.state == AppState.COMPLETED)

        assert engine.tts_rate_wpm == 140
        assert engine.progress.confirmed_cursor == 4
        # After "Done through writing" (index 4), adaptive controller sizes up to 5 words
        # and reads the rest cleanly in chunk 2.
        assert tts.spoken_texts[0] == "Hi, I am writing"
        assert tts.spoken_texts[1] == "Hi, I am writing"
        assert tts.spoken_texts[2] == "this very clear sample document."
    finally:
        engine.shutdown()


def test_manual_progress_confirmation_and_correction() -> None:
    clock = FakeClock()
    tts = ScriptedTTS()
    mic = ScriptedMic(
        responses=[([0.2] * 160, None)],  # Unrecognized first utterance
        tts_ref=tts,
        clock=clock,
        advance_per_capture_s=5.0,
    )
    stt = ScriptedSTT(
        results=[STTResult(transcript="unmatched noise")],
        loaded=True,
    )
    cfg = PaceWriteConfig(
        initial_chunk_size=4,
        post_tts_settle_ms=0,
        checkpoint_overlap_words=None,
    )
    engine = ReadingEngine(cfg, tts, stt, mic, clock=clock, max_silent_retries=0)
    try:
        doc = "Hi, I am writing the paragraph."
        assert engine.start(doc) is True
        _wait_until(lambda: engine.state == AppState.PAUSED)
        assert engine.progress.confirmed_cursor == 0

        # User supplies corrected phrase "I am" -> overlap resumes at "I am writing..."
        engine.confirm_manual_progress("I am")
        _wait_until(lambda: len(tts.spoken_texts) == 2)
        assert engine.progress.confirmed_cursor == 3
        assert tts.spoken_texts[1] == "I am writing the paragraph."

        # User confirms the active chunk directly -> completes document
        engine.confirm_manual_progress(None)
        _wait_until(lambda: engine.state == AppState.COMPLETED)
        assert engine.progress.confirmed_cursor == 6
    finally:
        engine.shutdown()


def test_most_recent_word_drag_back_and_muted_mic_monitor() -> None:
    clock = FakeClock()
    tts = ScriptedTTS()
    muted_alerts: list[bool] = []
    spoken_words: list[tuple[int, int]] = []

    class MonitorMic(ScriptedMic):
        def monitor_voice_activity(
            self,
            sample_rate: int,
            device_index: int | None,
            stop_event: threading.Event,
            on_speech_detected: Callable[[], None],
        ) -> None:
            on_speech_detected()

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
            if not self.responses:
                stop_event.wait(timeout=2.0)
                return None, None
            return super().capture_utterance(
                sample_rate,
                device_index,
                silence_timeout_ms,
                max_duration_s,
                stop_event,
                on_level,
                no_speech_timeout_s=no_speech_timeout_s,
            )

    mic = MonitorMic(
        responses=[([0.2] * 160, None)],
        tts_ref=tts,
        clock=clock,
        advance_per_capture_s=4.0,
    )
    stt = ScriptedSTT(
        results=[STTResult(transcript="I am")],
        loaded=True,
    )
    # Default config uses checkpoint_overlap_words=1 (drags back to most recent matched word).
    cfg = PaceWriteConfig(initial_chunk_size=4, post_tts_settle_ms=0)
    engine = ReadingEngine(
        cfg,
        tts,
        stt,
        mic,
        callbacks=EngineCallbacks(
            on_word_spoken=lambda s, e: spoken_words.append((s, e)),
            on_muted_speech_detected=lambda: muted_alerts.append(True),
        ),
        clock=clock,
    )
    try:
        assert engine.start("Hi, I am writing the paragraph.") is True
        _wait_until(lambda: len(tts.spoken_texts) >= 2 and engine.state == AppState.LISTENING)
        # "I am" -> most recent matched word is "am" (index 2), resumes from "am writing the paragraph."
        assert tts.spoken_texts[1] == "am writing the paragraph."

        # Toggle mic Off -> transitions to PAUSED and passive monitor fires muted speech alert.
        engine.set_mic_enabled(False)
        _wait_until(lambda: engine.state == AppState.PAUSED and len(muted_alerts) >= 1)
    finally:
        engine.shutdown()


def test_auto_advance_after_pause_emits_timer_and_advances() -> None:
    clock = FakeClock()
    tts = ScriptedTTS()
    mic = ScriptedMic(
        responses=[(None, None), (None, None)],
        tts_ref=tts,
        clock=clock,
        advance_per_capture_s=2.0,
    )
    stt = ScriptedSTT(loaded=True)
    pause_started: list[tuple[int, int, float]] = []
    pause_stopped: list[bool] = []
    cfg = PaceWriteConfig(
        initial_chunk_size=4,
        adaptive_chunking=False,
        fixed_chunk_size=4,
        auto_advance_after_pause=True,
        post_tts_settle_ms=0,
    )
    engine = ReadingEngine(
        cfg,
        tts,
        stt,
        mic,
        callbacks=EngineCallbacks(
            on_pause_timer_started=lambda s, e, d: pause_started.append((s, e, d)),
            on_pause_timer_stopped=lambda: pause_stopped.append(True),
        ),
        clock=clock,
    )
    try:
        doc = "First sentence ends here. Second sentence follows next."
        assert engine.start(doc) is True
        _wait_until(lambda: engine.state == AppState.COMPLETED, timeout=4.0)
        assert tts.spoken_texts == [
            "First sentence ends here.",
            "Second sentence follows next.",
        ]
        assert len(pause_started) >= 1
        assert pause_started[0][0] == 0
        assert pause_started[0][2] > 0.0
        assert len(pause_stopped) >= 1
        assert getattr(mic, "last_no_speech_timeout_s", None) is not None
    finally:
        engine.shutdown()


def test_error_recovery_start_and_stop_prevents_continued_speech() -> None:
    clock = FakeClock()
    tts = ScriptedTTS()
    mic = ScriptedMic(responses=[([0.1] * 160, None)], tts_ref=tts, clock=clock)
    stt = ScriptedSTT(
        results=[STTResult(transcript="next", language="en")],
        loaded=False,
        load_error=RuntimeError("transient stt load failure"),
    )
    errors: list[str] = []
    cfg = PaceWriteConfig(initial_chunk_size=4, post_tts_settle_ms=0)
    engine = ReadingEngine(
        cfg,
        tts,
        stt,
        mic,
        callbacks=EngineCallbacks(on_error=lambda msg: errors.append(msg)),
        clock=clock,
    )
    try:
        assert engine.start("Hello world test.") is True
        _wait_until(lambda: engine.state == AppState.ERROR)
        assert errors and "transient stt load failure" in errors[0]

        # Clear load failure and restart directly from ERROR without crashing engine loop.
        stt.load_error = None
        assert engine.start("Fresh text after error.") is True
        _wait_until(lambda: len(tts.spoken_texts) >= 1)
        assert tts.spoken_texts[0].startswith("Fresh text")

        # Calling stop() must prevent any further queued speech.
        count_before_stop = len(tts.spoken_texts)
        engine.stop()
        _wait_until(lambda: engine.state == AppState.READY)
        time.sleep(0.08)
        assert len(tts.spoken_texts) == count_before_stop
    finally:
        engine.shutdown()


def test_speak_punctuation_expands_symbols_for_tts_and_keeps_original_word_spans() -> None:
    clock = FakeClock()
    tts = ScriptedTTS()
    mic = ScriptedMic(
        responses=[(None, None)],
        tts_ref=tts,
        clock=clock,
        advance_per_capture_s=2.0,
    )
    stt = ScriptedSTT(loaded=True)
    cfg = PaceWriteConfig(
        initial_chunk_size=6,
        adaptive_chunking=False,
        fixed_chunk_size=6,
        speak_punctuation=True,
        auto_advance_after_pause=True,
        post_tts_settle_ms=0,
    )
    engine = ReadingEngine(cfg, tts, stt, mic, clock=clock)
    try:
        assert engine.start("Hello, world!") is True
        _wait_until(lambda: engine.state == AppState.COMPLETED, timeout=4.0)
        assert tts.spoken_texts == ["Hello comma world exclamation mark"]
    finally:
        engine.shutdown()


def test_speed_learns_faster_on_next_slower_on_backward_drag_and_resumes_from_pause() -> None:
    class PausedResumeMic(ScriptedMic):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.paused_listen_calls = 0

        def listen_while_paused(
            self,
            sample_rate: int,
            device_index: int | None,
            stop_event: threading.Event,
        ) -> list[float] | None:
            self.paused_listen_calls += 1
            if self.paused_listen_calls == 1:
                time.sleep(0.05)
                return [0.2] * 160
            stop_event.wait(timeout=1.0)
            return None

    clock = FakeClock()
    tts = ScriptedTTS()
    mic = PausedResumeMic(
        responses=[
            ([0.2] * 160, None),  # 1: voice "next" in 2s -> WPM increases above initial 35
            ([0.2] * 160, None),  # 2: voice backward drag "i am testing" -> slows WPM & jumps to "testing"
            ([0.2] * 160, None),  # 3: voice "wait" -> PAUSED (triggers listen_while_paused -> "start" resumes!)
            ([0.2] * 160, None),  # 4: voice "next" after resuming
            (None, None),         # 5: auto-advance remaining chunk
        ],
        tts_ref=tts,
        clock=clock,
        advance_per_capture_s=2.0,
    )
    stt = ScriptedSTT(
        results=[
            STTResult(transcript="next"),
            STTResult(transcript="i am testing"),
            STTResult(transcript="wait"),
            STTResult(transcript="start"),
            STTResult(transcript="next"),
        ],
        loaded=True,
    )
    paces: list[float] = []
    cfg = PaceWriteConfig(
        initial_chunk_size=4,
        adaptive_chunking=False,
        fixed_chunk_size=4,
        initial_wpm=35.0,
        auto_advance_after_pause=True,
        post_tts_settle_ms=0,
    )
    engine = ReadingEngine(
        cfg,
        tts,
        stt,
        mic,
        callbacks=EngineCallbacks(on_pace_updated=lambda p: paces.append(p.smoothed_wpm)),
        clock=clock,
    )
    try:
        doc = "hi i am testing it to check weather it works or not"
        assert engine.start(doc) is True
        _wait_until(lambda: engine.state == AppState.COMPLETED, timeout=5.0)
        # 1st PaceUpdate came from fast "next" (4 words / 2s -> higher than 35 WPM)
        assert len(paces) >= 2
        assert paces[0] > 35.0
        # 2nd PaceUpdate came from backward interruption "i am testing" -> slowed down!
        assert paces[1] < paces[0]
        # Dragged back to "testing" in a SINGLE command ("testing it to check...")
        assert any(s.startswith("testing it to check") for s in tts.spoken_texts)
        assert mic.paused_listen_calls >= 1
    finally:
        engine.shutdown()
