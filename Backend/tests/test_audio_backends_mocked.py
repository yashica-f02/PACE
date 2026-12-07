"""Unit tests for WindowsSAPI5TTSBackend and SoundDeviceMicrophoneBackend using fakes."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np

from pacewrite_backend.audio.microphone import SoundDeviceMicrophoneBackend
from pacewrite_backend.audio.text_to_speech import (
    CompositeTTSBackend,
    KokoroOnnxTTSBackend,
    WindowsSAPI5TTSBackend,
)


class FakePyttsx3Driver:
    def __init__(self, hold_until_stopped: bool = False) -> None:
        self.voices = [SimpleNamespace(id="v-david", name="David", languages=["en-US"])]
        self.props: dict[str, Any] = {"voice": "v-david", "rate": 160}
        self.callbacks: dict[str, Callable[..., None]] = {}
        self.hold_until_stopped = hold_until_stopped
        self.stopped = False
        self.ended = False
        self._iterations = 0
        self._speaking = False

    def getProperty(self, name: str) -> Any:
        if name == "voices":
            return self.voices
        return self.props.get(name)

    def setProperty(self, name: str, value: Any) -> None:
        self.props[name] = value

    def connect(self, event_name: str, cb: Callable[..., None]) -> str:
        self.callbacks[event_name] = cb
        return event_name

    def disconnect(self, token: str) -> None:
        self.callbacks.pop(token, None)

    def say(self, text: str) -> None:
        self._speaking = True
        self._iterations = 0

    def startLoop(self, use_driver_loop: bool = True) -> None:
        pass

    def iterate(self) -> None:
        self._iterations += 1
        if not self.hold_until_stopped and self._iterations >= 2 and self._speaking:
            self._speaking = False
            cb = self.callbacks.get("finished-utterance")
            if cb:
                cb(completed=True)

    def stop(self) -> None:
        self.stopped = True
        if self._speaking:
            self._speaking = False
            cb = self.callbacks.get("finished-utterance")
            if cb:
                cb(completed=False)

    def endLoop(self) -> None:
        self.ended = True


def test_sapi5_tts_backend_lists_voices_speaks_and_notifies_completion() -> None:
    driver = FakePyttsx3Driver()
    tts = WindowsSAPI5TTSBackend(driver_factory=lambda: driver)
    try:
        voices = tts.list_voices()
        assert len(voices) == 1
        assert voices[0].name == "David"

        done = threading.Event()
        results: list[bool] = []
        errors: list[str] = []

        tts.speak(
            text="Hi, I am writing.",
            voice_id="v-david",
            rate_wpm=150,
            on_finished=lambda interrupted: (results.append(interrupted), done.set()),
            on_error=errors.append,
        )
        assert done.wait(timeout=2.0)
        assert errors == []
        assert results == [False]
        assert driver.props["rate"] == 150
    finally:
        tts.shutdown()


def test_sapi5_tts_backend_safe_stop_reports_interrupted() -> None:
    driver = FakePyttsx3Driver(hold_until_stopped=True)
    tts = WindowsSAPI5TTSBackend(driver_factory=lambda: driver)
    try:
        done = threading.Event()
        results: list[bool] = []

        tts.speak(
            text="Long sentence to interrupt.",
            voice_id="v-david",
            rate_wpm=160,
            on_finished=lambda interrupted: (results.append(interrupted), done.set()),
            on_error=lambda _: done.set(),
        )
        time.sleep(0.05)
        tts.stop()
        assert done.wait(timeout=2.0)
        assert results == [True]
        assert driver.stopped is True
    finally:
        tts.shutdown()


def test_sapi5_tts_backend_handles_missing_driver_gracefully() -> None:
    def broken_factory() -> Any:
        raise RuntimeError("No voices installed")

    tts = WindowsSAPI5TTSBackend(driver_factory=broken_factory)
    try:
        assert tts.list_voices() == []
        errors: list[str] = []
        done = threading.Event()
        tts.speak("Test", "", 160, lambda _: done.set(), lambda e: (errors.append(e), done.set()))
        assert done.wait(timeout=2.0)
        assert len(errors) == 1
        assert "No voices installed" in errors[0]
    finally:
        tts.shutdown()


class FakeSoundDeviceModule:
    def __init__(self, devices: list[dict[str, Any]], blocks: list[np.ndarray]) -> None:
        self._devices = devices
        self._blocks = blocks

    def query_devices(self) -> list[dict[str, Any]]:
        return self._devices

    def InputStream(self, samplerate: int, channels: int, dtype: str, blocksize: int, device: Any, callback: Callable[..., None]) -> Any:
        blocks = list(self._blocks)

        class _Stream:
            def __enter__(self) -> "_Stream":
                def push() -> None:
                    for blk in blocks:
                        callback(blk.reshape(-1, 1), len(blk), None, None)
                        time.sleep(0.005)

                threading.Thread(target=push, daemon=True).start()
                return self

            def __exit__(self, *_: Any) -> None:
                pass

        return _Stream()


def test_sounddevice_mic_captures_speech_and_stops_on_trailing_silence() -> None:
    # 2 quiet calibration blocks, 4 speech blocks, 10 trailing silence blocks @ 30ms each
    quiet = np.zeros(480, dtype=np.float32)
    speech = np.full(480, 0.2, dtype=np.float32)
    blocks = [quiet, quiet, speech, speech, speech, speech] + [quiet] * 12

    fake_sd = FakeSoundDeviceModule(
        devices=[{"name": "Mock Mic", "max_input_channels": 1, "default_samplerate": 16000.0}],
        blocks=blocks,
    )
    mic = SoundDeviceMicrophoneBackend(sd_module=fake_sd, speech_threshold_rms=0.02, block_duration_ms=30)

    levels: list[float] = []
    samples, err = mic.capture_utterance(
        sample_rate=16000,
        device_index=None,
        silence_timeout_ms=150,
        max_duration_s=3.0,
        stop_event=threading.Event(),
        on_level=levels.append,
    )
    assert err is None
    assert samples is not None
    assert len(samples) >= 480 * 4
    assert len(levels) > 0


def test_sounddevice_mic_returns_none_on_silence_or_missing_device() -> None:
    quiet = np.zeros(480, dtype=np.float32)
    fake_sd_silent = FakeSoundDeviceModule(
        devices=[{"name": "Mock Mic", "max_input_channels": 1, "default_samplerate": 16000.0}],
        blocks=[quiet] * 10,
    )
    mic = SoundDeviceMicrophoneBackend(
        sd_module=fake_sd_silent,
        speech_threshold_rms=0.02,
        no_speech_timeout_s=0.5,
    )
    samples, err = mic.capture_utterance(
        sample_rate=16000,
        device_index=None,
        silence_timeout_ms=200,
        max_duration_s=1.0,
        stop_event=threading.Event(),
    )
    assert err is None
    assert samples is None

    fake_sd_empty = FakeSoundDeviceModule(devices=[], blocks=[])
    mic_no_dev = SoundDeviceMicrophoneBackend(sd_module=fake_sd_empty)
    samples2, err2 = mic_no_dev.capture_utterance(
        sample_rate=16000,
        device_index=None,
        silence_timeout_ms=200,
        max_duration_s=1.0,
        stop_event=threading.Event(),
    )
    assert samples2 is None
    assert err2 is not None and "No microphone" in err2


def test_kokoro_tts_backend_lists_female_male_voices_speaks_and_stops(tmp_path: Any) -> None:
    model_path = tmp_path / "kokoro-v1.0.int8.onnx"
    voices_path = tmp_path / "voices-v1.0.bin"
    model_path.write_bytes(b"fake-onnx")
    with voices_path.open("wb") as fp:
        np.savez(
            fp,
            af_heart=np.zeros((2, 1, 256), dtype=np.float32),
            am_michael=np.zeros((2, 1, 256), dtype=np.float32),
        )

    class FakeKokoro:
        def __init__(self) -> None:
            self.calls: list[tuple[str, str, float, str]] = []

        def get_voices(self) -> list[str]:
            return ["af_heart", "am_michael"]

        def create(
            self, text: str, voice: str, speed: float = 1.0, lang: str = "en-us"
        ) -> tuple[np.ndarray, int]:
            self.calls.append((text, voice, speed, lang))
            return np.zeros(24000, dtype=np.float32), 24000

    fake_kokoro = FakeKokoro()

    def fake_player(
        samples: Any,
        sample_rate: int,
        stop_event: threading.Event,
        on_progress: Callable[[float], None] | None = None,
    ) -> bool:
        if on_progress is not None:
            on_progress(0.5)
            on_progress(1.0)
        return stop_event.is_set()

    backend = KokoroOnnxTTSBackend(
        model_dir=tmp_path,
        kokoro_factory=lambda _m, _v: fake_kokoro,
        audio_player=fake_player,
    )
    try:
        voices = backend.list_voices()
        ids = {v.voice_id for v in voices}
        names = " ".join(v.name for v in voices)
        assert "kokoro:af_heart" in ids
        assert "kokoro:am_michael" in ids
        assert "Female" in names and "Male" in names

        words: list[tuple[int, int]] = []
        done = threading.Event()
        finished_flags: list[bool] = []
        backend.speak(
            "Hello world",
            "kokoro:am_michael",
            155,
            lambda interrupted: (finished_flags.append(interrupted), done.set()),
            lambda err: (_ for _ in ()).throw(AssertionError(err)),
            on_word=lambda s, l: words.append((s, l)),
        )
        assert done.wait(timeout=2.0)
        assert finished_flags == [False]
        assert fake_kokoro.calls[-1][1] == "am_michael"
        assert len(words) >= 2
    finally:
        backend.shutdown()


def test_composite_tts_backend_routes_between_kokoro_and_sapi5(tmp_path: Any) -> None:
    model_path = tmp_path / "kokoro-v1.0.int8.onnx"
    voices_path = tmp_path / "voices-v1.0.bin"
    model_path.write_bytes(b"fake-onnx")
    with voices_path.open("wb") as fp:
        np.savez(fp, af_heart=np.zeros((1, 1, 256), dtype=np.float32))

    spoken_kokoro: list[str] = []
    kokoro = KokoroOnnxTTSBackend(
        model_dir=tmp_path,
        kokoro_factory=lambda _m, _v: SimpleNamespace(
            get_voices=lambda: ["af_heart"],
            create=lambda t, voice, speed=1.0, lang="en-us": (
                spoken_kokoro.append(f"{voice}:{t}"),
                (np.zeros(2400, dtype=np.float32), 24000),
            )[1],
        ),
        audio_player=lambda _s, _sr, _stop, _prog=None: False,
    )
    driver = FakePyttsx3Driver()
    sapi5 = WindowsSAPI5TTSBackend(driver_factory=lambda: driver)
    composite = CompositeTTSBackend([kokoro, sapi5])
    try:
        voices = composite.list_voices()
        assert any(v.voice_id == "kokoro:af_heart" for v in voices)
        assert any(v.voice_id == "v-david" for v in voices)

        done1 = threading.Event()
        composite.speak(
            "Via Kokoro",
            "kokoro:af_heart",
            155,
            lambda _: done1.set(),
            lambda e: (_ for _ in ()).throw(AssertionError(e)),
        )
        assert done1.wait(timeout=2.0)
        assert spoken_kokoro == ["af_heart:Via Kokoro"]

        done2 = threading.Event()
        composite.speak(
            "Via SAPI5",
            "v-david",
            160,
            lambda _: done2.set(),
            lambda e: (_ for _ in ()).throw(AssertionError(e)),
        )
        assert done2.wait(timeout=2.0)
        assert driver.props["voice"] == "v-david"
    finally:
        composite.shutdown()


def test_sounddevice_mic_captures_when_speech_starts_on_first_block() -> None:
    # Simulate user speaking immediately on frame 0 (must NOT raise noise_floor above speech).
    speech = np.full(480, 0.15, dtype=np.float32)
    quiet = np.zeros(480, dtype=np.float32)
    blocks = [speech] * 8 + [quiet] * 10
    fake_sd = FakeSoundDeviceModule(
        devices=[{"name": "Mock Mic", "max_input_channels": 1, "default_samplerate": 16000.0}],
        blocks=blocks,
    )
    mic = SoundDeviceMicrophoneBackend(
        sd_module=fake_sd, speech_threshold_rms=0.02, block_duration_ms=30
    )
    samples, err = mic.capture_utterance(
        sample_rate=16000,
        device_index=None,
        silence_timeout_ms=150,
        max_duration_s=3.0,
        stop_event=threading.Event(),
    )
    assert err is None
    assert samples is not None
    assert len(samples) >= 480 * 5
