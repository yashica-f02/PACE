"""Windows SAPI5 Text-to-Speech backend using pyttsx3 on a dedicated COM STA thread."""

from __future__ import annotations

import os
import queue
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable, Sequence

from pacewrite_backend.audio.interfaces import TTSBackend
from pacewrite_backend.models import VoiceInfo


class WindowsSAPI5TTSBackend(TTSBackend):
    """Non-blocking Windows SAPI5 TTS actor isolated on a single COM STA thread."""

    def __init__(self, driver_factory: Callable[[], Any] | None = None) -> None:
        self._driver_factory = driver_factory or self._default_pyttsx3_factory
        self._cmd_queue: queue.Queue[tuple[str, tuple[Any, ...]]] = queue.Queue()
        self._stop_requested = threading.Event()
        self._seq_lock = threading.Lock()
        self._speak_seq: int = 0
        self._shutdown_requested = False
        self._ready_event = threading.Event()
        self._init_error: str | None = None

        self._worker = threading.Thread(
            target=self._com_loop, name="PaceWriteSAPI5TTS", daemon=True
        )
        self._worker.start()
        self._ready_event.wait(timeout=5.0)

    @staticmethod
    def _default_pyttsx3_factory() -> Any:
        import pyttsx3

        return pyttsx3.init(driverName="sapi5")

    def list_voices(self) -> list[VoiceInfo]:
        """Return installed SAPI5 voices on the system, or [] if none/unavailable."""
        result_q: queue.Queue[list[VoiceInfo]] = queue.Queue(maxsize=1)
        self._cmd_queue.put(("list_voices", (result_q,)))
        try:
            return result_q.get(timeout=5.0)
        except queue.Empty:
            return []

    def speak(
        self,
        text: str,
        voice_id: str,
        rate_wpm: int,
        on_finished: Callable[[bool], None],
        on_error: Callable[[str], None],
        on_word: Callable[[int, int], None] | None = None,
    ) -> None:
        """Queue asynchronous playback of a single chunk."""
        if self._shutdown_requested:
            on_error("TTS backend has been shut down.")
            return
        with self._seq_lock:
            self._speak_seq += 1
            seq = self._speak_seq
            self._stop_requested.clear()
        self._cmd_queue.put(
            ("speak", (seq, text, voice_id, rate_wpm, on_finished, on_error, on_word))
        )

    def stop(self) -> None:
        """Safely request cancellation of active and queued speech playback."""
        with self._seq_lock:
            self._speak_seq += 1
            self._stop_requested.set()

    def shutdown(self) -> None:
        """Stop playback and terminate the dedicated COM STA thread."""
        self._shutdown_requested = True
        self._stop_requested.set()
        self._cmd_queue.put(("shutdown", ()))
        if self._worker.is_alive():
            self._worker.join(timeout=3.0)

    def _com_loop(self) -> None:
        pythoncom = None
        try:
            import pythoncom as _pythoncom

            pythoncom = _pythoncom
            pythoncom.CoInitialize()
        except Exception:
            pythoncom = None

        engine = None
        try:
            try:
                engine = self._driver_factory()
            except Exception as exc:
                self._init_error = f"Unable to initialize Windows SAPI5 TTS: {exc}"
                engine = None
            finally:
                self._ready_event.set()

            while not self._shutdown_requested:
                try:
                    cmd, payload = self._cmd_queue.get(timeout=0.1)
                except queue.Empty:
                    continue

                if cmd == "shutdown":
                    break
                elif cmd == "list_voices":
                    (result_q,) = payload
                    result_q.put(self._query_voices(engine))
                elif cmd == "speak":
                    seq, text, voice_id, rate_wpm, on_finished, on_error, on_word = payload
                    with self._seq_lock:
                        is_stale = seq != self._speak_seq or self._stop_requested.is_set()
                    if is_stale:
                        on_finished(True)
                    else:
                        self._execute_speak(
                            engine, text, voice_id, rate_wpm, on_finished, on_error, on_word
                        )
        finally:
            if engine is not None:
                try:
                    engine.stop()
                except Exception:
                    pass
            if pythoncom is not None:
                try:
                    pythoncom.CoUninitialize()
                except Exception:
                    pass

    def _query_voices(self, engine: Any) -> list[VoiceInfo]:
        if engine is None:
            return []
        voices: list[VoiceInfo] = []
        seen_names: set[str] = set()

        # 1. Standard SAPI5 voices via pyttsx3
        try:
            raw_voices = engine.getProperty("voices") or []
            for v in raw_voices:
                name = str(getattr(v, "name", "Unknown Voice"))
                langs = [str(x) for x in (getattr(v, "languages", None) or [])]
                voices.append(
                    VoiceInfo(
                        voice_id=str(getattr(v, "id", "")),
                        name=name,
                        languages=langs,
                    )
                )
                seen_names.add(name.casefold().replace(" desktop", ""))
        except Exception:
            pass

        # 2. Additional Windows Speech_OneCore voices (e.g., Microsoft Mark)
        if not self._is_fake_driver(engine):
            for oc in self._query_onecore_voices():
                norm_name = oc.name.casefold().replace(" desktop", "")
                if norm_name not in seen_names:
                    voices.append(oc)
                    seen_names.add(norm_name)

        # Put Microsoft Mark first if present (generally clearer than legacy David).
        voices.sort(key=lambda v: (0 if "mark" in v.name.casefold() else 1, v.name.casefold()))
        return voices

    @staticmethod
    def _is_fake_driver(engine: Any) -> bool:
        return not hasattr(engine, "proxy")

    @staticmethod
    def _query_onecore_voices() -> list[VoiceInfo]:
        try:
            import comtypes.client

            cat = comtypes.client.CreateObject("SAPI.SpObjectTokenCategory")
            cat.SetId(
                r"HKEY_LOCAL_MACHINE\SOFTWARE\Microsoft\Speech_OneCore\Voices", False
            )
            tokens = cat.EnumerateTokens()
            result: list[VoiceInfo] = []
            for i in range(tokens.Count):
                tok = tokens.Item(i)
                vid = str(tok.Id)
                name = str(tok.GetDescription())
                langs: list[str] = []
                try:
                    lang_hex = tok.GetAttribute("Language")
                    if str(lang_hex).lower().startswith("409"):
                        langs = ["en-US"]
                    elif str(lang_hex).lower().startswith("809"):
                        langs = ["en-GB"]
                    elif str(lang_hex).lower().startswith("4009"):
                        langs = ["en-IN"]
                except Exception:
                    pass
                result.append(VoiceInfo(voice_id=vid, name=name, languages=langs))
            return result
        except Exception:
            return []

    @staticmethod
    def _apply_onecore_voice(engine: Any, voice_id: str) -> bool:
        try:
            import comtypes.client

            cat = comtypes.client.CreateObject("SAPI.SpObjectTokenCategory")
            cat.SetId(
                r"HKEY_LOCAL_MACHINE\SOFTWARE\Microsoft\Speech_OneCore\Voices", False
            )
            tokens = cat.EnumerateTokens()
            for i in range(tokens.Count):
                tok = tokens.Item(i)
                if str(tok.Id) == voice_id:
                    engine.proxy._driver._tts.Voice = tok
                    return True
        except Exception:
            return False
        return False

    def _execute_speak(
        self,
        engine: Any,
        text: str,
        voice_id: str,
        rate_wpm: int,
        on_finished: Callable[[bool], None],
        on_error: Callable[[str], None],
        on_word: Callable[[int, int], None] | None = None,
    ) -> None:
        if engine is None:
            on_error(self._init_error or "No Windows SAPI5 TTS engine available.")
            return

        if not text.strip():
            on_finished(False)
            return

        done_event = threading.Event()
        completed_flag = {"completed": True}

        def handle_finished(name: Any = None, completed: bool = True, **_: Any) -> None:
            completed_flag["completed"] = bool(completed)
            done_event.set()

        def handle_word(
            name: Any = None, location: int = 0, length: int = 0, **_: Any
        ) -> None:
            if on_word is not None and length > 0:
                try:
                    on_word(int(location), int(length))
                except Exception:
                    pass

        token = None
        word_token = None
        try:
            if voice_id:
                try:
                    engine.setProperty("voice", voice_id)
                except Exception as exc:
                    if not self._apply_onecore_voice(engine, voice_id):
                        on_error(f"Selected voice unavailable: {exc}")
                        return

            engine.setProperty("rate", int(rate_wpm))
            token = engine.connect("finished-utterance", handle_finished)
            if on_word is not None:
                word_token = engine.connect("started-word", handle_word)

            engine.say(text)
            engine.startLoop(False)

            word_count = max(1, len(text.split()))
            max_wait_s = max(8.0, word_count * 2.5 + 5.0)
            deadline = time.monotonic() + max_wait_s
            stop_sent = False

            while not done_event.is_set():
                if self._stop_requested.is_set() and not stop_sent:
                    engine.stop()
                    stop_sent = True
                    completed_flag["completed"] = False

                if time.monotonic() > deadline:
                    engine.stop()
                    completed_flag["completed"] = False
                    raise TimeoutError("TTS playback timed out waiting for completion.")

                engine.iterate()
                time.sleep(0.02)

            engine.endLoop()
            interrupted = self._stop_requested.is_set() or (not completed_flag["completed"])
            on_finished(interrupted)
        except Exception as exc:
            try:
                engine.endLoop()
            except Exception:
                pass
            on_error(f"TTS playback error: {exc}")
        finally:
                if word_token is not None and hasattr(engine, "disconnect"):
                    try:
                        engine.disconnect(word_token)
                    except Exception:
                        pass
                if token is not None and hasattr(engine, "disconnect"):
                    try:
                        engine.disconnect(token)
                    except Exception:
                        pass


def default_kokoro_cache_dir() -> Path:
    """Return local AppData directory containing Kokoro-82M ONNX files."""
    local_app_data = os.environ.get("LOCALAPPDATA")
    base = (
        Path(local_app_data) / "PaceWrite" / "models"
        if local_app_data
        else Path.home() / ".pacewrite" / "models"
    )
    return base / "kokoro-v1.0-int8"


# Featured Kokoro-82M English voices (Female & Male, US & UK) presented cleanly in UI.
_KOKORO_VOICE_CATALOG: tuple[tuple[str, str, str], ...] = (
    ("af_heart", "Kokoro Heart (Female, US)", "en-US"),
    ("af_bella", "Kokoro Bella (Female, US)", "en-US"),
    ("af_nicole", "Kokoro Nicole (Female, US - Smooth)", "en-US"),
    ("af_sarah", "Kokoro Sarah (Female, US)", "en-US"),
    ("am_michael", "Kokoro Michael (Male, US - Smooth)", "en-US"),
    ("am_onyx", "Kokoro Onyx (Male, US - Deep)", "en-US"),
    ("am_fenrir", "Kokoro Fenrir (Male, US)", "en-US"),
    ("am_adam", "Kokoro Adam (Male, US)", "en-US"),
    ("bf_emma", "Kokoro Emma (Female, UK)", "en-GB"),
    ("bm_george", "Kokoro George (Male, UK)", "en-GB"),
    ("bm_lewis", "Kokoro Lewis (Male, UK)", "en-GB"),
)

_KOKORO_VOICE_PREFIX = "kokoro:"


def _kokoro_language_for_id(raw_voice: str) -> tuple[str, str]:
    """Return (espeak_lang, bcp47_lang) for an English Kokoro voice ID."""
    if raw_voice.startswith("b"):
        return "en-gb", "en-GB"
    return "en-us", "en-US"


def _compute_word_schedule(text: str, total_duration_s: float) -> list[tuple[float, int, int]]:
    """Compute proportional (trigger_time_s, char_offset, char_length) pairs for live highlights."""
    matches = list(re.finditer(r"\S+", text))
    if not matches:
        return []
    weights: list[float] = []
    for m in matches:
        tok = m.group(0)
        w = max(1.0, float(len(tok)))
        if tok.endswith((".", "!", "?")):
            w += 3.0
        elif tok.endswith((",", ";", ":")):
            w += 1.5
        weights.append(w)
    total_w = sum(weights) or 1.0
    usable_s = max(0.05, total_duration_s * 0.94)
    schedule: list[tuple[float, int, int]] = []
    acc = 0.0
    for m, w in zip(matches, weights):
        schedule.append(((acc / total_w) * usable_s, m.start(), m.end() - m.start()))
        acc += w
    return schedule


class KokoroOnnxTTSBackend(TTSBackend):
    """Offline Kokoro-82M INT8 neural TTS backend powered by kokoro-onnx and sounddevice."""

    def __init__(
        self,
        model_dir: Path | str | None = None,
        kokoro_factory: Callable[[Path, Path], Any] | None = None,
        audio_player: Callable[
            [Any, int, threading.Event, Callable[[float], None] | None], bool
        ]
        | None = None,
    ) -> None:
        self._model_dir = Path(model_dir) if model_dir else default_kokoro_cache_dir()
        self._kokoro_factory = kokoro_factory or self._default_kokoro_factory
        self._audio_player = audio_player or self._default_play_samples
        self._kokoro: Any | None = None
        self._load_lock = threading.Lock()
        self._cmd_queue: queue.Queue[tuple[str, tuple[Any, ...]]] = queue.Queue()
        self._stop_requested = threading.Event()
        self._seq_lock = threading.Lock()
        self._speak_seq: int = 0
        self._shutdown_requested = False

        self._worker = threading.Thread(
            target=self._worker_loop, name="PaceWriteKokoroTTS", daemon=True
        )
        self._worker.start()

    @staticmethod
    def _default_kokoro_factory(model_path: Path, voices_path: Path) -> Any:
        from kokoro_onnx import Kokoro

        return Kokoro(str(model_path), str(voices_path))

    def _model_paths(self) -> tuple[Path, Path]:
        return (
            self._model_dir / "kokoro-v1.0.int8.onnx",
            self._model_dir / "voices-v1.0.bin",
        )

    def is_available(self) -> bool:
        """Return True when cached Kokoro model and voice embeddings exist locally."""
        model_path, voices_path = self._model_paths()
        return (
            model_path.is_file()
            and model_path.stat().st_size > 0
            and voices_path.is_file()
            and voices_path.stat().st_size > 0
        )

    def preload(self) -> bool:
        """Pre-load the ONNX Kokoro model into memory if cached locally."""
        if not self.is_available():
            return False
        try:
            self._ensure_loaded()
            return True
        except Exception:
            return False

    def _ensure_loaded(self) -> Any:
        with self._load_lock:
            if self._kokoro is not None:
                return self._kokoro
            model_path, voices_path = self._model_paths()
            if not self.is_available():
                raise FileNotFoundError(
                    f"Kokoro-82M model files not found in '{self._model_dir}'."
                )
            self._kokoro = self._kokoro_factory(model_path, voices_path)
            return self._kokoro

    def list_voices(self) -> list[VoiceInfo]:
        """Return English Kokoro female and male voices when cached locally."""
        if not self.is_available():
            return []
        try:
            if self._kokoro is not None:
                available = set(self._kokoro.get_voices())
            else:
                import numpy as np

                _, voices_path = self._model_paths()
                with np.load(voices_path) as data:
                    available = set(data.files)
        except Exception:
            available = {raw for raw, _, _ in _KOKORO_VOICE_CATALOG}

        voices: list[VoiceInfo] = []
        seen: set[str] = set()
        for raw_name, label, bcp47 in _KOKORO_VOICE_CATALOG:
            if raw_name in available:
                voices.append(
                    VoiceInfo(
                        voice_id=f"{_KOKORO_VOICE_PREFIX}{raw_name}",
                        name=label,
                        languages=[bcp47],
                    )
                )
                seen.add(raw_name)

        # Include any additional English Kokoro voices present in voices-v1.0.bin
        for raw_name in sorted(available):
            if raw_name in seen:
                continue
            if raw_name.startswith(("af_", "am_", "bf_", "bm_")):
                gender = "Female" if raw_name[1] == "f" else "Male"
                accent = "UK" if raw_name[0] == "b" else "US"
                bcp47 = "en-GB" if raw_name[0] == "b" else "en-US"
                short = raw_name.split("_", 1)[1].capitalize()
                voices.append(
                    VoiceInfo(
                        voice_id=f"{_KOKORO_VOICE_PREFIX}{raw_name}",
                        name=f"Kokoro {short} ({gender}, {accent})",
                        languages=[bcp47],
                    )
                )
        return voices

    def speak(
        self,
        text: str,
        voice_id: str,
        rate_wpm: int,
        on_finished: Callable[[bool], None],
        on_error: Callable[[str], None],
        on_word: Callable[[int, int], None] | None = None,
    ) -> None:
        if self._shutdown_requested:
            on_error("Kokoro TTS backend has been shut down.")
            return
        with self._seq_lock:
            self._speak_seq += 1
            seq = self._speak_seq
            self._stop_requested.clear()
        self._cmd_queue.put(
            ("speak", (seq, text, voice_id, rate_wpm, on_finished, on_error, on_word))
        )

    def stop(self) -> None:
        with self._seq_lock:
            self._speak_seq += 1
            self._stop_requested.set()

    def shutdown(self) -> None:
        self._shutdown_requested = True
        self._stop_requested.set()
        self._cmd_queue.put(("shutdown", ()))
        if self._worker.is_alive():
            self._worker.join(timeout=3.0)

    def _worker_loop(self) -> None:
        while not self._shutdown_requested:
            try:
                cmd, payload = self._cmd_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if cmd == "shutdown":
                break
            if cmd == "speak":
                seq, text, voice_id, rate_wpm, on_finished, on_error, on_word = payload
                with self._seq_lock:
                    is_stale = seq != self._speak_seq or self._stop_requested.is_set()
                if is_stale:
                    on_finished(True)
                else:
                    self._execute_speak(
                        seq, text, voice_id, rate_wpm, on_finished, on_error, on_word
                    )

    @staticmethod
    def _default_play_samples(
        samples: Any,
        sample_rate: int,
        stop_event: threading.Event,
        on_progress_s: Callable[[float], None] | None = None,
    ) -> bool:
        import numpy as np
        import sounddevice as sd

        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        if len(arr) == 0:
            return False
        block_frames = max(256, int(sample_rate * 0.04))
        interrupted = False
        with sd.OutputStream(samplerate=sample_rate, channels=1, dtype="float32") as stream:
            idx = 0
            while idx < len(arr):
                if stop_event.is_set():
                    interrupted = True
                    break
                end = min(len(arr), idx + block_frames)
                chunk = arr[idx:end].reshape(-1, 1)
                stream.write(chunk)
                idx = end
                if on_progress_s is not None:
                    on_progress_s(idx / float(sample_rate))
        return interrupted

    def _execute_speak(
        self,
        seq: int,
        text: str,
        voice_id: str,
        rate_wpm: int,
        on_finished: Callable[[bool], None],
        on_error: Callable[[str], None],
        on_word: Callable[[int, int], None] | None,
    ) -> None:
        if not text.strip():
            on_finished(False)
            return

        try:
            kokoro = self._ensure_loaded()
            raw_voice = (
                voice_id[len(_KOKORO_VOICE_PREFIX) :]
                if voice_id.startswith(_KOKORO_VOICE_PREFIX)
                else voice_id
            ) or "af_heart"
            espeak_lang, _ = _kokoro_language_for_id(raw_voice)
            speed = max(0.5, min(2.0, round(float(rate_wpm) / 155.0, 2)))

            samples, sample_rate = kokoro.create(
                text,
                voice=raw_voice,
                speed=speed,
                lang=espeak_lang,
            )

            with self._seq_lock:
                if seq != self._speak_seq or self._stop_requested.is_set():
                    on_finished(True)
                    return

            total_s = float(len(samples)) / float(max(1, sample_rate))
            schedule = _compute_word_schedule(text, total_s) if on_word is not None else []
            next_idx = {"i": 0}
            if schedule and on_word is not None:
                _, s0, l0 = schedule[0]
                next_idx["i"] = 1
                try:
                    on_word(s0, l0)
                except Exception:
                    pass

            def on_progress(elapsed_s: float) -> None:
                if on_word is None:
                    return
                while next_idx["i"] < len(schedule):
                    trig_t, char_off, char_len = schedule[next_idx["i"]]
                    if elapsed_s + 0.015 >= trig_t:
                        next_idx["i"] += 1
                        try:
                            on_word(char_off, char_len)
                        except Exception:
                            pass
                    else:
                        break

            interrupted = self._audio_player(
                samples, int(sample_rate), self._stop_requested, on_progress
            )
            on_finished(bool(interrupted or self._stop_requested.is_set()))
        except Exception as exc:
            on_error(f"Kokoro TTS error: {exc}")


class CompositeTTSBackend(TTSBackend):
    """Routes voice listing and playback across multiple TTS backends seamlessly."""

    def __init__(self, backends: Sequence[TTSBackend]) -> None:
        self._backends = list(backends)

    def preload(self) -> None:
        """Warm up any backend that supports background preloading."""
        for backend in self._backends:
            preload_fn = getattr(backend, "preload", None)
            if callable(preload_fn):
                try:
                    preload_fn()
                except Exception:
                    pass

    def list_voices(self) -> list[VoiceInfo]:
        voices: list[VoiceInfo] = []
        for backend in self._backends:
            try:
                voices.extend(backend.list_voices())
            except Exception:
                continue
        return voices

    def _select_backend(self, voice_id: str) -> TTSBackend | None:
        if voice_id.startswith(_KOKORO_VOICE_PREFIX):
            for backend in self._backends:
                if isinstance(backend, KokoroOnnxTTSBackend):
                    return backend
        for backend in self._backends:
            try:
                vids = {v.voice_id for v in backend.list_voices()}
            except Exception:
                vids = set()
            if voice_id and voice_id in vids:
                return backend
        for backend in self._backends:
            try:
                if backend.list_voices():
                    return backend
            except Exception:
                continue
        return self._backends[0] if self._backends else None

    def speak(
        self,
        text: str,
        voice_id: str,
        rate_wpm: int,
        on_finished: Callable[[bool], None],
        on_error: Callable[[str], None],
        on_word: Callable[[int, int], None] | None = None,
    ) -> None:
        target = self._select_backend(voice_id)
        if target is None:
            on_error("No TTS backend available.")
            return
        for backend in self._backends:
            if backend is not target:
                backend.stop()
        target.speak(text, voice_id, rate_wpm, on_finished, on_error, on_word=on_word)

    def stop(self) -> None:
        for backend in self._backends:
            backend.stop()

    def shutdown(self) -> None:
        for backend in self._backends:
            backend.shutdown()
