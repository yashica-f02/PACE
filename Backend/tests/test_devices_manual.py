"""Opt-in Windows real-device integration tests for SAPI5 TTS and sounddevice mic.

Run explicitly with: PACEWRITE_RUN_DEVICE_TESTS=1 pytest Backend/tests/test_devices_manual.py -v
"""

from __future__ import annotations

import os
import threading

import pytest

from pacewrite_backend.audio.microphone import SoundDeviceMicrophoneBackend
from pacewrite_backend.audio.text_to_speech import WindowsSAPI5TTSBackend

pytestmark = pytest.mark.skipif(
    os.environ.get("PACEWRITE_RUN_DEVICE_TESTS") != "1",
    reason="Real audio hardware test; set PACEWRITE_RUN_DEVICE_TESTS=1 to run.",
)


def test_real_windows_sapi5_tts_playback_and_stop() -> None:
    tts = WindowsSAPI5TTSBackend()
    try:
        voices = tts.list_voices()
        assert len(voices) > 0, "Expected at least one Windows SAPI5 voice"

        done = threading.Event()
        errors: list[str] = []
        interrupted_flags: list[bool] = []
        tts.speak(
            text="PaceWrite audio check.",
            voice_id=voices[0].voice_id,
            rate_wpm=180,
            on_finished=lambda interrupted: (interrupted_flags.append(interrupted), done.set()),
            on_error=lambda err: (errors.append(err), done.set()),
        )
        assert done.wait(timeout=8.0), "Timed out waiting for SAPI5 playback completion"
        assert errors == []
        assert interrupted_flags == [False]
    finally:
        tts.shutdown()


def test_real_windows_microphone_stream_open_and_clean_stop() -> None:
    mic = SoundDeviceMicrophoneBackend(no_speech_timeout_s=0.6)
    devices = mic.list_input_devices()
    assert len(devices) > 0, "Expected at least one Windows audio input device"

    stop_evt = threading.Event()
    timer = threading.Timer(0.4, stop_evt.set)
    timer.start()
    try:
        samples, err = mic.capture_utterance(
            sample_rate=16000,
            device_index=None,
            silence_timeout_ms=500,
            max_duration_s=1.0,
            stop_event=stop_evt,
        )
        assert err is None
        # Stopped cleanly via stop_event or ambient silence without error.
        assert samples is None or isinstance(samples, list)
    finally:
        timer.cancel()
