"""Modular local Speech-to-Text backends (ONNX Runtime Whisper & optional faster-whisper)."""

from __future__ import annotations

import os
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from config import PaceWriteConfig
from pacewrite_backend.audio.interfaces import STTBackend
from pacewrite_backend.models import STTResult

_ONNX_WHISPER_REPOS: dict[str, str] = {
    "tiny": "onnx-community/whisper-tiny",
    "base": "onnx-community/whisper-base",
    "small": "onnx-community/whisper-small",
}

_REQUIRED_ONNX_WHISPER_FILES: tuple[str, ...] = (
    "config.json",
    "generation_config.json",
    "preprocessor_config.json",
    "vocab.json",
    "added_tokens.json",
    "tokenizer.json",
    "onnx/encoder_model_int8.onnx",
    "onnx/decoder_model_merged_int8.onnx",
)


def default_model_cache_dir(model_size: str, quantization: str = "int8") -> Path:
    """Return the local offline model cache directory for a Whisper ONNX model."""
    local_app_data = os.environ.get("LOCALAPPDATA")
    base = (
        Path(local_app_data) / "PaceWrite" / "models"
        if local_app_data
        else Path.home() / ".pacewrite" / "models"
    )
    return base / f"whisper-{model_size}-{quantization}"


class OnnxWhisperSTTBackend(STTBackend):
    """Offline CPU INT8 Whisper STT backend powered by onnxruntime and onnx-asr."""

    def __init__(
        self,
        model_size: str = "base",
        cache_dir: str | Path | None = None,
        quantization: str = "int8",
        offline_only: bool = False,
        default_language: str = "en",
        supported_languages: tuple[str, ...] = ("en",),
        model_loader: Callable[[Path], Any] | None = None,
    ) -> None:
        self._model_size = model_size
        self._quantization = quantization
        self._offline_only = offline_only
        self._default_language = default_language
        self._supported_languages = supported_languages
        self._cache_dir = (
            Path(cache_dir)
            if cache_dir
            else default_model_cache_dir(model_size, quantization)
        )
        self._model_loader = model_loader or self._default_onnx_asr_loader
        self._lock = threading.RLock()
        self._model: Any | None = None

    @property
    def model_dir(self) -> Path:
        """Resolved local directory containing the cached ONNX model files."""
        return self._cache_dir

    def is_cached(self) -> bool:
        """Return True when all required ONNX Whisper files are present locally."""
        return all(
            (self._cache_dir / rel).is_file() and (self._cache_dir / rel).stat().st_size > 0
            for rel in _REQUIRED_ONNX_WHISPER_FILES
        )

    def ensure_downloaded(self) -> Path:
        """Ensure required ONNX Whisper files exist locally, downloading only if missing."""
        if self.is_cached():
            return self._cache_dir

        if self._offline_only:
            raise FileNotFoundError(
                f"Whisper ONNX model not found in '{self._cache_dir}' and offline_only=True."
            )

        repo_id = _ONNX_WHISPER_REPOS.get(self._model_size)
        if repo_id is None:
            raise ValueError(
                f"Unsupported ONNX Whisper model_size '{self._model_size}'. "
                f"Supported: {sorted(_ONNX_WHISPER_REPOS)}."
            )

        self._cache_dir.mkdir(parents=True, exist_ok=True)
        for rel in _REQUIRED_ONNX_WHISPER_FILES:
            dest = self._cache_dir / rel
            if dest.is_file() and dest.stat().st_size > 0:
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://huggingface.co/{repo_id}/resolve/main/{rel}"
            self._download_with_retry(url, dest)
        return self._cache_dir

    @staticmethod
    def _download_with_retry(url: str, dest: Path, max_attempts: int = 5) -> None:
        last_exc: Exception | None = None
        for attempt in range(max_attempts):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "PaceWrite/0.1"})
                with urllib.request.urlopen(req, timeout=60) as resp:
                    data = resp.read()
                tmp = dest.with_suffix(dest.suffix + ".tmp")
                tmp.write_bytes(data)
                tmp.replace(dest)
                return
            except Exception as exc:
                last_exc = exc
                if attempt + 1 < max_attempts:
                    time.sleep(1.5)
        raise RuntimeError(
            f"Failed to download '{url}' after {max_attempts} attempts ({last_exc}). "
            "Verify your network connection or place the cached ONNX model files in the local PaceWrite models folder."
        )

    def _default_onnx_asr_loader(self, model_dir: Path) -> Any:
        import onnx_asr

        return onnx_asr.load_model(
            "whisper",
            path=str(model_dir),
            quantization=self._quantization,
            providers=["CPUExecutionProvider"],
        )

    def load(self) -> None:
        """Load the cached ONNX Whisper model onto CPUExecutionProvider."""
        with self._lock:
            if self._model is not None:
                return
            model_dir = self.ensure_downloaded()
            self._model = self._model_loader(model_dir)

    def is_loaded(self) -> bool:
        """Return True when the ONNX Whisper session is ready."""
        with self._lock:
            return self._model is not None

    def transcribe(
        self,
        audio_samples: Sequence[float],
        sample_rate: int,
        language: str | None = None,
        initial_prompt: str | None = None,
    ) -> STTResult:
        """Transcribe audio samples using local ONNX Whisper CPU inference."""
        with self._lock:
            model = self._model
        if model is None:
            return STTResult(error="Speech recognition model is not loaded.")

        if not audio_samples:
            return STTResult(transcript="", language=language, confidence=0.0)

        waveform = np.asarray(audio_samples, dtype=np.float32).reshape(-1)
        rms = float(np.sqrt(np.mean(np.square(waveform)))) if waveform.size else 0.0
        if waveform.size == 0 or rms < 1e-6:
            return STTResult(transcript="", language=language, confidence=0.0)

        requested = (language or self._default_language).strip().casefold()
        if requested not in self._supported_languages:
            return STTResult(
                error=(
                    f"Unsupported recognition language '{language}'. "
                    f"Supported languages: {list(self._supported_languages)}."
                )
            )

        try:
            # initial_prompt is accepted by the STTBackend interface for future prompt-capable backends.
            text = model.recognize(
                waveform,
                sample_rate=int(sample_rate),
                language=requested,
            )
            cleaned = str(text).strip()
            return STTResult(
                transcript=cleaned,
                language=requested,
                confidence=None,
                error=None,
            )
        except Exception as exc:
            return STTResult(error=f"ONNX Whisper transcription failed: {exc}")

    def unload(self) -> None:
        """Release the loaded ONNX model."""
        with self._lock:
            self._model = None


class FasterWhisperSTTBackend(STTBackend):
    """Modular faster-whisper CPU INT8 backend (optional; blocked if OS blocks ctranslate2.dll)."""

    def __init__(
        self,
        model_size: str = "base",
        device: str = "cpu",
        compute_type: str = "int8",
        cache_dir: str | Path | None = None,
    ) -> None:
        self._model_size = model_size
        self._device = device
        self._compute_type = compute_type
        self._cache_dir = str(cache_dir) if cache_dir else None
        self._model: Any | None = None

    def load(self) -> None:
        try:
            from faster_whisper import WhisperModel
        except OSError as exc:
            raise RuntimeError(
                f"faster-whisper native library could not be loaded ({exc}). "
                "Use 'onnx_whisper' backend on systems where Application Control blocks ctranslate2.dll."
            ) from exc

        kwargs: dict[str, Any] = {
            "device": self._device,
            "compute_type": self._compute_type,
        }
        if self._cache_dir:
            kwargs["download_root"] = self._cache_dir
        self._model = WhisperModel(self._model_size, **kwargs)

    def is_loaded(self) -> bool:
        return self._model is not None

    def transcribe(
        self,
        audio_samples: Sequence[float],
        sample_rate: int,
        language: str | None = None,
        initial_prompt: str | None = None,
    ) -> STTResult:
        if self._model is None:
            return STTResult(error="faster-whisper model is not loaded.")
        if not audio_samples:
            return STTResult(transcript="", language=language, confidence=0.0)
        waveform = np.asarray(audio_samples, dtype=np.float32).reshape(-1)
        lang_arg = None if language in (None, "", "auto") else language
        try:
            segments, info = self._model.transcribe(
                waveform,
                language=lang_arg,
                initial_prompt=initial_prompt,
                vad_filter=True,
            )
            seg_list = list(segments)
            text = " ".join(s.text.strip() for s in seg_list if s.text.strip()).strip()
            avg_lp = (
                float(np.mean([s.avg_logprob for s in seg_list]))
                if seg_list
                else None
            )
            no_sp = (
                float(np.mean([s.no_speech_prob for s in seg_list]))
                if seg_list
                else None
            )
            return STTResult(
                transcript=text,
                language=getattr(info, "language", lang_arg),
                confidence=getattr(info, "language_probability", None),
                avg_logprob=avg_lp,
                no_speech_prob=no_sp,
            )
        except Exception as exc:
            return STTResult(error=f"faster-whisper transcription failed: {exc}")

    def unload(self) -> None:
        self._model = None


def create_stt_backend(config: PaceWriteConfig) -> STTBackend:
    """Instantiate the configured STTBackend implementation."""
    backend = config.stt_backend.strip().casefold()
    cache = config.model_cache_dir or None
    if backend in ("onnx_whisper", "onnx", "onnx-asr"):
        return OnnxWhisperSTTBackend(
            model_size=config.stt_model_size,
            cache_dir=cache,
            quantization=config.stt_compute_type or "int8",
            default_language=config.stt_language,
        )
    if backend == "faster_whisper":
        return FasterWhisperSTTBackend(
            model_size=config.stt_model_size,
            device=config.stt_device,
            compute_type=config.stt_compute_type,
            cache_dir=cache,
        )
    raise ValueError(f"Unsupported stt_backend '{config.stt_backend}'.")
