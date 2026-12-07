"""Abstract interfaces for replaceable TTS, STT, and Microphone backends."""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable, Sequence

from pacewrite_backend.models import STTResult, VoiceInfo


@dataclass(frozen=True)
class AudioDeviceInfo:
    """Metadata describing a local audio input device."""

    device_index: int
    name: str
    max_input_channels: int
    default_samplerate: float


class TTSBackend(ABC):
    """Replaceable Text-to-Speech backend interface (SAPI5, Piper, or mock)."""

    @abstractmethod
    def list_voices(self) -> list[VoiceInfo]:
        """Return installed voices; empty list if none are available."""

    @abstractmethod
    def speak(
        self,
        text: str,
        voice_id: str,
        rate_wpm: int,
        on_finished: Callable[[bool], None],
        on_error: Callable[[str], None],
        on_word: Callable[[int, int], None] | None = None,
    ) -> None:
        """Speak one chunk asynchronously and invoke on_finished(interrupted)."""

    @abstractmethod
    def stop(self) -> None:
        """Safely stop active speech playback if any."""

    @abstractmethod
    def shutdown(self) -> None:
        """Release underlying TTS engine resources."""


class STTBackend(ABC):
    """Replaceable local Speech-to-Text backend interface."""

    @abstractmethod
    def load(self) -> None:
        """Load or initialize the speech recognition model."""

    @abstractmethod
    def is_loaded(self) -> bool:
        """Return True when the recognition model is ready for inference."""

    @abstractmethod
    def transcribe(
        self,
        audio_samples: Sequence[float],
        sample_rate: int,
        language: str | None = None,
        initial_prompt: str | None = None,
    ) -> STTResult:
        """Transcribe 16 kHz mono audio samples and return structured STTResult."""

    @abstractmethod
    def unload(self) -> None:
        """Release loaded model resources."""


class MicrophoneBackend(ABC):
    """Replaceable microphone capture backend interface."""

    @abstractmethod
    def list_input_devices(self) -> list[AudioDeviceInfo]:
        """Return available audio input devices."""

    @abstractmethod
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
        """Capture one utterance and return (samples, error_message)."""

    def monitor_voice_activity(
        self,
        sample_rate: int,
        device_index: int | None,
        stop_event: threading.Event,
        on_speech_detected: Callable[[], None],
    ) -> None:
        """Optional passive RMS-only listener while mic dictation is muted (stores nothing)."""
        return None

    def listen_while_paused(
        self,
        sample_rate: int,
        device_index: int | None,
        stop_event: threading.Event,
    ) -> list[float] | None:
        """Optionally capture one short utterance while paused to detect 'resume'/'start'."""
        return None
