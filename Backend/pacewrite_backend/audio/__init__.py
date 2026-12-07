"""Audio interfaces, deterministic command parser, TTS, STT, and microphone backends."""

from pacewrite_backend.audio.command_parser import CommandParser, CommandType, ParsedCommand
from pacewrite_backend.audio.interfaces import (
    AudioDeviceInfo,
    MicrophoneBackend,
    STTBackend,
    TTSBackend,
)
from pacewrite_backend.audio.microphone import SoundDeviceMicrophoneBackend
from pacewrite_backend.audio.speech_recognition import (
    FasterWhisperSTTBackend,
    OnnxWhisperSTTBackend,
    create_stt_backend,
)
from pacewrite_backend.audio.text_to_speech import WindowsSAPI5TTSBackend

__all__ = [
    "AudioDeviceInfo",
    "CommandParser",
    "CommandType",
    "FasterWhisperSTTBackend",
    "MicrophoneBackend",
    "OnnxWhisperSTTBackend",
    "ParsedCommand",
    "STTBackend",
    "SoundDeviceMicrophoneBackend",
    "TTSBackend",
    "WindowsSAPI5TTSBackend",
    "create_stt_backend",
]
