"""Unit tests for OnnxWhisperSTTBackend and STT factory using mocks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from config import PaceWriteConfig
from pacewrite_backend.audio.interfaces import STTBackend
from pacewrite_backend.audio.speech_recognition import (
    _REQUIRED_ONNX_WHISPER_FILES,
    FasterWhisperSTTBackend,
    OnnxWhisperSTTBackend,
    create_stt_backend,
)


def _populate_fake_cache(cache_dir: Path) -> None:
    for rel in _REQUIRED_ONNX_WHISPER_FILES:
        p = cache_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"stub")


def test_onnx_stt_backend_implements_unchanged_interface(tmp_path: Path) -> None:
    _populate_fake_cache(tmp_path)

    class FakeModel:
        def __init__(self) -> None:
            self.calls: list[tuple[int, int, str | None]] = []

        def recognize(self, waveform: Any, sample_rate: int, language: str | None = None) -> str:
            self.calls.append((len(waveform), sample_rate, language))
            return " I am "

    fake = FakeModel()
    stt = OnnxWhisperSTTBackend(
        model_size="base",
        cache_dir=tmp_path,
        offline_only=True,
        model_loader=lambda _: fake,
    )
    assert isinstance(stt, STTBackend)
    assert stt.is_cached() is True
    assert stt.is_loaded() is False

    # Unloaded guard
    unloaded_res = stt.transcribe([0.2] * 160, 16000)
    assert unloaded_res.error is not None

    stt.load()
    assert stt.is_loaded() is True

    # Silence fast-path
    silent_res = stt.transcribe([0.0] * 160, 16000)
    assert silent_res.transcript == ""
    assert silent_res.error is None
    assert fake.calls == []

    # Active speech transcription defaults to English ("en")
    res = stt.transcribe([0.15] * 320, 16000)
    assert res.error is None
    assert res.transcript == "I am"
    assert res.language == "en"
    assert fake.calls == [(320, 16000, "en")]

    # Non-English language rejected cleanly in English-only version
    bad_lang = stt.transcribe([0.15] * 320, 16000, language="hi")
    assert bad_lang.error is not None
    assert "Unsupported recognition language" in bad_lang.error

    stt.unload()
    assert stt.is_loaded() is False


def test_onnx_stt_offline_only_raises_when_model_missing(tmp_path: Path) -> None:
    stt = OnnxWhisperSTTBackend(model_size="base", cache_dir=tmp_path, offline_only=True)
    with pytest.raises(FileNotFoundError):
        stt.load()


def test_onnx_stt_handles_inference_exception_cleanly(tmp_path: Path) -> None:
    _populate_fake_cache(tmp_path)

    class BrokenModel:
        def recognize(self, *args: Any, **kwargs: Any) -> str:
            raise RuntimeError("ONNX runtime fault")

    stt = OnnxWhisperSTTBackend(
        model_size="base",
        cache_dir=tmp_path,
        offline_only=True,
        model_loader=lambda _: BrokenModel(),
    )
    stt.load()
    res = stt.transcribe([0.2] * 160, 16000)
    assert res.error is not None
    assert "ONNX Whisper transcription failed" in res.error


def test_create_stt_backend_factory_supports_modular_backends() -> None:
    onnx_backend = create_stt_backend(PaceWriteConfig(stt_backend="onnx_whisper"))
    assert isinstance(onnx_backend, OnnxWhisperSTTBackend)

    fw_backend = create_stt_backend(PaceWriteConfig(stt_backend="faster_whisper"))
    assert isinstance(fw_backend, FasterWhisperSTTBackend)

    with pytest.raises(ValueError):
        create_stt_backend(PaceWriteConfig(stt_backend="unknown_engine"))
