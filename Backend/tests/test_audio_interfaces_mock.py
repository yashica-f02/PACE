"""Tests verifying Backend has zero PySide6 dependency and audio interfaces accept mocks."""

from __future__ import annotations

import sys
import threading
from typing import Callable, Sequence

from pacewrite_backend.audio.interfaces import (
    AudioDeviceInfo,
    MicrophoneBackend,
    STTBackend,
    TTSBackend,
)
from pacewrite_backend.models import STTResult, VoiceInfo


class MockTTS(TTSBackend):
    def __init__(self) -> None:
        self.spoken: list[str] = []
        self.stopped = False

    def list_voices(self) -> list[VoiceInfo]:
        return [VoiceInfo(voice_id="mock-en", name="Mock Voice", languages=["en-US"])]

    def speak(
        self,
        text: str,
        voice_id: str,
        rate_wpm: int,
        on_finished: Callable[[bool], None],
        on_error: Callable[[str], None],
        on_word: Callable[[int, int], None] | None = None,
    ) -> None:
        self.spoken.append(text)
        on_finished(False)

    def stop(self) -> None:
        self.stopped = True

    def shutdown(self) -> None:
        pass


class MockSTT(STTBackend):
    def __init__(self) -> None:
        self._loaded = False

    def load(self) -> None:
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
        return STTResult(transcript="I am", language="en", confidence=0.95)

    def unload(self) -> None:
        self._loaded = False


class MockMic(MicrophoneBackend):
    def list_input_devices(self) -> list[AudioDeviceInfo]:
        return [
            AudioDeviceInfo(
                device_index=0,
                name="Mock Mic",
                max_input_channels=1,
                default_samplerate=16000.0,
            )
        ]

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
        return [0.0] * 160, None


def test_backend_is_independent_of_pyside6() -> None:
    import subprocess
    from pathlib import Path

    backend_pkg = Path(__file__).resolve().parent.parent / "pacewrite_backend"
    for py_file in backend_pkg.rglob("*.py"):
        content = py_file.read_text(encoding="utf-8")
        assert "PySide6" not in content, f"PySide6 reference found in {py_file}"

    code = (
        "import sys; "
        "import pacewrite_backend, pacewrite_backend.core, pacewrite_backend.audio, pacewrite_backend.storage; "
        "assert 'PySide6' not in sys.modules"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(backend_pkg.parent),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_mock_audio_interfaces_work_without_real_hardware() -> None:
    tts = MockTTS()
    stt = MockSTT()
    mic = MockMic()

    assert len(tts.list_voices()) == 1
    finished: list[bool] = []
    tts.speak("Hello world.", "mock-en", 160, finished.append, lambda _: None)
    assert finished == [False]
    assert tts.spoken == ["Hello world."]

    stt.load()
    assert stt.is_loaded() is True
    samples, err = mic.capture_utterance(16000, None, 1200, 8.0, threading.Event())
    assert err is None and samples is not None
    res = stt.transcribe(samples, 16000)
    assert res.has_text and res.transcript == "I am"
