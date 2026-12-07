r"""Opt-in integration & latency benchmark for OnnxWhisperSTTBackend (English whisper-base INT8).

Run explicitly with:
    $env:PACEWRITE_RUN_STT_TESTS='1'; .\.venv\Scripts\python.exe -m pytest Backend\tests\test_stt_onnx_manual.py -v -s
"""

from __future__ import annotations

import os
import time
import wave
from pathlib import Path

import numpy as np
import pytest

from pacewrite_backend.audio.speech_recognition import OnnxWhisperSTTBackend

pytestmark = pytest.mark.skipif(
    os.environ.get("PACEWRITE_RUN_STT_TESTS") != "1",
    reason="Real ONNX Whisper integration benchmark; set PACEWRITE_RUN_STT_TESTS=1 to run.",
)


def _synthesize_sapi5_wav(text: str, wav_path: Path) -> tuple[np.ndarray, int]:
    """Synthesize English speech locally via Windows SAPI5 SpFileStream to 16kHz mono float32."""
    import comtypes.client
    from comtypes.gen import SpeechLib

    voice = comtypes.client.CreateObject("SAPI.SpVoice")
    stream = comtypes.client.CreateObject("SAPI.SpFileStream")
    fmt = comtypes.client.CreateObject("SAPI.SpAudioFormat")
    fmt.Type = 18  # SAFT16kHz16BitMono
    stream.Format = fmt
    stream.Open(str(wav_path), SpeechLib.SSFMCreateForWrite)
    voice.AudioOutputStream = stream
    voice.Speak(text)
    stream.Close()

    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return samples, sr


def test_onnx_whisper_base_int8_english_accuracy_and_latency(tmp_path: Path) -> None:
    stt = OnnxWhisperSTTBackend(
        model_size="base",
        quantization="int8",
        offline_only=True,
        default_language="en",
    )
    assert stt.is_cached(), f"Expected cached whisper-base INT8 in {stt.model_dir}"

    t_load0 = time.perf_counter()
    stt.load()
    load_ms = (time.perf_counter() - t_load0) * 1000.0
    print(f"\n[MODEL LOAD] whisper-base INT8 loaded in {load_ms:.1f} ms")

    cases: list[tuple[str, str, list[str]]] = [
        ("english_sentence", "Hi, I am writing the paragraph.", ["writing", "paragraph"]),
        ("short_checkpoint_1", "I am", ["i am"]),
        ("short_checkpoint_2", "I am writing", ["i am writing"]),
        ("command_done_through", "Done through writing", ["done through writing"]),
        ("command_repeat_from", "Repeat from the paragraph", ["repeat from", "paragraph"]),
        ("command_next", "Next", ["next"]),
        ("command_repeat", "Repeat", ["repeat"]),
        ("command_pause", "Pause", ["pause"]),
        ("command_resume", "Resume", ["resume"]),
        ("command_slower", "Slower", ["slower"]),
        ("command_faster", "Faster", ["faster"]),
    ]

    try:
        for idx, (label, text, expected_substrings) in enumerate(cases):
            wav_path = tmp_path / f"{idx}_{label}.wav"
            samples, sr = _synthesize_sapi5_wav(text, wav_path)
            dur_s = len(samples) / float(sr)

            t0 = time.perf_counter()
            res = stt.transcribe(samples.tolist(), sr, language="en")
            latency_ms = (time.perf_counter() - t0) * 1000.0

            print(
                f"[{label}] lang={res.language} | audio={dur_s:.2f}s | "
                f"latency={latency_ms:.1f}ms | expected='{text}' | got='{res.transcript}' | err={res.error}"
            )
            assert res.error is None
            assert res.language == "en"
            norm_got = res.transcript.casefold()
            for sub in expected_substrings:
                assert sub in norm_got
    finally:
        stt.unload()
