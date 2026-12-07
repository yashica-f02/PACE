"""Local microphone capture with NumPy RMS voice-activity and silence detection."""

from __future__ import annotations

import collections
import queue
import threading
import time
from typing import Any, Callable

import numpy as np

from pacewrite_backend.audio.interfaces import AudioDeviceInfo, MicrophoneBackend


class SoundDeviceMicrophoneBackend(MicrophoneBackend):
    """Captures single utterances in RAM using sounddevice and NumPy VAD."""

    def __init__(
        self,
        sd_module: Any | None = None,
        speech_threshold_rms: float = 0.015,
        block_duration_ms: int = 30,
        pre_roll_ms: int = 180,
        no_speech_timeout_s: float = 4.0,
    ) -> None:
        self._sd = sd_module
        self.speech_threshold_rms = speech_threshold_rms
        self.block_duration_ms = max(10, block_duration_ms)
        self.pre_roll_ms = max(0, pre_roll_ms)
        self.no_speech_timeout_s = max(0.5, no_speech_timeout_s)

    def _get_sd(self) -> Any:
        if self._sd is None:
            import sounddevice as sd

            self._sd = sd
        return self._sd

    def list_input_devices(self) -> list[AudioDeviceInfo]:
        """Return available audio input devices."""
        sd = self._get_sd()
        try:
            raw_devices = sd.query_devices()
        except Exception as exc:
            raise RuntimeError(f"Failed to query audio input devices: {exc}") from exc

        devices: list[AudioDeviceInfo] = []
        for idx, dev in enumerate(raw_devices):
            in_ch = int(dev.get("max_input_channels", 0))
            if in_ch > 0:
                devices.append(
                    AudioDeviceInfo(
                        device_index=idx,
                        name=str(dev.get("name", f"Device {idx}")),
                        max_input_channels=in_ch,
                        default_samplerate=float(dev.get("default_samplerate", 16000.0)),
                    )
                )
        return devices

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
        """Record one spoken utterance until trailing silence, max duration, or stop_event."""
        sd = self._get_sd()

        try:
            devices = self.list_input_devices()
        except Exception as exc:
            return None, str(exc)

        if not devices:
            return None, "No microphone input device detected on this system."

        block_frames = max(160, int(sample_rate * (self.block_duration_ms / 1000.0)))
        pre_roll_blocks = max(1, int(self.pre_roll_ms / self.block_duration_ms))
        pre_roll: collections.deque[np.ndarray] = collections.deque(
            maxlen=pre_roll_blocks
        )
        captured_blocks: list[np.ndarray] = []

        audio_q: queue.Queue[np.ndarray] = queue.Queue()
        stream_error: list[str] = []

        def callback(indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
            if status:
                # Track XRuns gently without failing unless fatal stream open fails.
                pass
            audio_q.put(np.array(indata[:, 0], dtype=np.float32, copy=True))

        try:
            stream = sd.InputStream(
                samplerate=sample_rate,
                channels=1,
                dtype="float32",
                blocksize=block_frames,
                device=device_index,
                callback=callback,
            )
        except Exception as exc:
            return None, f"Unable to open microphone stream: {exc}"

        speech_started = False
        silence_ms = 0.0
        noise_floor = self.speech_threshold_rms * 0.5
        calibration_blocks = 0
        start_time = time.monotonic()

        effective_no_speech = (
            max(0.5, float(no_speech_timeout_s))
            if no_speech_timeout_s is not None
            else self.no_speech_timeout_s
        )
        try:
            with stream:
                while not stop_event.is_set():
                    elapsed = time.monotonic() - start_time
                    if elapsed >= max_duration_s:
                        break
                    if not speech_started and elapsed >= min(
                        max_duration_s, effective_no_speech
                    ):
                        break

                    try:
                        block = audio_q.get(timeout=0.05)
                    except queue.Empty:
                        continue

                    rms = float(np.sqrt(np.mean(np.square(block))))
                    if on_level is not None:
                        try:
                            on_level(min(1.0, rms * 5.0))
                        except Exception:
                            pass

                    if not speech_started:
                        # Only adapt noise_floor from quiet ambient frames so speaking
                        # immediately when listening opens never raises the threshold.
                        if calibration_blocks < 5 and rms < max(self.speech_threshold_rms * 2.5, 0.05):
                            noise_floor = min(
                                0.03,
                                (noise_floor * calibration_blocks + rms)
                                / (calibration_blocks + 1),
                            )
                            calibration_blocks += 1

                        dynamic_thresh = max(self.speech_threshold_rms, noise_floor * 2.5)
                        pre_roll.append(block)
                        if rms >= dynamic_thresh:
                            speech_started = True
                            silence_ms = 0.0
                            captured_blocks.extend(pre_roll)
                            pre_roll.clear()
                    else:
                        captured_blocks.append(block)
                        if rms < max(self.speech_threshold_rms * 0.75, noise_floor * 1.8):
                            silence_ms += (len(block) / float(sample_rate)) * 1000.0
                            if silence_ms >= silence_timeout_ms:
                                break
                        else:
                            silence_ms = 0.0
        except Exception as exc:
            stream_error.append(f"Microphone recording failed: {exc}")

        if stream_error:
            return None, stream_error[0]

        if stop_event.is_set() or not speech_started or not captured_blocks:
            return None, None

        merged = np.concatenate(captured_blocks)
        return merged.tolist(), None

    def monitor_voice_activity(
        self,
        sample_rate: int,
        device_index: int | None,
        stop_event: threading.Event,
        on_speech_detected: Callable[[], None],
    ) -> None:
        """Passively detect voice onset while Mic is Off without storing audio or running STT."""
        sd = self._get_sd()
        try:
            if not self.list_input_devices():
                return
        except Exception:
            return

        block_frames = max(160, int(sample_rate * (self.block_duration_ms / 1000.0)))
        audio_q: queue.Queue[np.ndarray] = queue.Queue(maxsize=32)

        def callback(indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
            try:
                audio_q.put_nowait(np.array(indata[:, 0], dtype=np.float32, copy=True))
            except queue.Full:
                pass

        try:
            stream = sd.InputStream(
                samplerate=sample_rate,
                channels=1,
                dtype="float32",
                blocksize=block_frames,
                device=device_index,
                callback=callback,
            )
        except Exception:
            return

        consecutive_loud = 0
        last_notify = 0.0
        noise_floor = self.speech_threshold_rms * 0.5
        cal_count = 0

        try:
            with stream:
                while not stop_event.is_set():
                    try:
                        block = audio_q.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    rms = float(np.sqrt(np.mean(np.square(block))))
                    if cal_count < 6:
                        noise_floor = (noise_floor * cal_count + rms) / (cal_count + 1)
                        cal_count += 1
                        continue

                    thresh = max(self.speech_threshold_rms * 1.4, noise_floor * 3.0)
                    if rms >= thresh:
                        consecutive_loud += 1
                        now = time.monotonic()
                        if consecutive_loud >= 4 and (now - last_notify) >= 6.0:
                            last_notify = now
                            consecutive_loud = 0
                            on_speech_detected()
                    else:
                        consecutive_loud = 0
        except Exception:
            return

    def listen_while_paused(
        self,
        sample_rate: int,
        device_index: int | None,
        stop_event: threading.Event,
    ) -> list[float] | None:
        """Wait for a spoken command ('resume'/'start') while paused without clipping onset."""
        return self.capture_utterance(
            sample_rate=sample_rate,
            device_index=device_index,
            silence_timeout_ms=650,
            max_duration_s=3.5,
            stop_event=stop_event,
            no_speech_timeout_s=1.5,
        )[0]
