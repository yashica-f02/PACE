"""Default configuration schema and constants for PaceWrite Backend."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


SUPPORTED_STT_LANGUAGES: tuple[str, ...] = ("en",)


def default_command_aliases() -> dict[str, list[str]]:
    """Return default English voice command aliases (extensible via config)."""
    return {
        "next": ["next", "continue", "hmm", "hm", "mm", "mhm", "okay", "done"],
        "repeat": ["repeat", "again"],
        "pause": ["pause", "stop reading", "wait", "hold on"],
        "resume": ["resume", "start again"],
        "slower": ["slower", "slow", "slow down"],
        "faster": ["faster", "fast", "speed up"],
        "repeat_from": ["repeat from"],
        "done_through": ["done through", "completed through"],
    }


@dataclass
class PaceWriteConfig:
    """Typed application configuration persisted as local JSON."""

    # Schema version for automatic migration of old defaults
    config_version: int = 3

    # Text chunking settings
    initial_chunk_size: int = 7
    min_chunk_size: int = 3
    max_chunk_size: int = 12
    target_chunk_seconds: float = 8.0
    adaptive_chunking: bool = True
    fixed_chunk_size: int = 7
    phrase_chunking: bool = True

    # Adaptive writing-speed settings
    initial_wpm: float = 35.0
    ema_alpha: float = 0.35
    min_wpm_clamp: float = 5.0
    max_wpm_clamp: float = 80.0
    min_elapsed_seconds: float = 0.5
    max_chunk_step_delta: int = 2
    auto_advance_after_pause: bool = True

    # Checkpoint matching & cursor overlap (1 = drag back to most recent matched word)
    checkpoint_overlap_words: int | None = 1
    match_threshold: float = 78.0
    ambiguity_margin: float = 6.0
    search_lookback_words: int = 12
    search_lookahead_words: int = 1

    # Text-to-Speech (Kokoro ONNX + SAPI5/OneCore)
    tts_voice_id: str = ""
    tts_rate_wpm: int = 155
    speak_punctuation: bool = False

    # Speech-to-Text (modular backend; English-only in current version)
    stt_backend: str = "onnx_whisper"
    stt_model_size: str = "base"
    stt_device: str = "cpu"
    stt_compute_type: str = "int8"
    stt_language: str = "en"
    model_cache_dir: str = ""

    # Microphone & recording behavior
    input_device_index: int | None = None
    sample_rate: int = 16000
    post_tts_settle_ms: int = 200
    silence_timeout_ms: int = 900
    max_utterance_seconds: float = 8.0
    save_recordings: bool = False  # Never store recordings by default

    # Deterministic voice command aliases
    command_aliases: dict[str, list[str]] = field(default_factory=default_command_aliases)

    def validated(self) -> "PaceWriteConfig":
        """Return a copy with numeric bounds sanitized."""
        min_c = max(1, min(self.min_chunk_size, 20))
        max_c = max(min_c, min(self.max_chunk_size, 30))
        init_c = max(min_c, min(self.initial_chunk_size, max_c))
        fixed_c = max(min_c, min(self.fixed_chunk_size, max_c))

        min_wpm = max(1.0, self.min_wpm_clamp)
        max_wpm = max(min_wpm, self.max_wpm_clamp)
        init_wpm = max(min_wpm, min(self.initial_wpm, max_wpm))

        alpha = max(0.05, min(self.ema_alpha, 1.0))
        target_s = max(1.0, min(self.target_chunk_seconds, 30.0))

        raw_lang = str(self.stt_language).strip().casefold()
        stt_lang = raw_lang if raw_lang in SUPPORTED_STT_LANGUAGES else SUPPORTED_STT_LANGUAGES[0]

        aliases = self.command_aliases or default_command_aliases()
        return PaceWriteConfig(
            config_version=int(self.config_version),
            initial_chunk_size=init_c,
            min_chunk_size=min_c,
            max_chunk_size=max_c,
            target_chunk_seconds=target_s,
            adaptive_chunking=bool(self.adaptive_chunking),
            fixed_chunk_size=fixed_c,
            phrase_chunking=bool(self.phrase_chunking),
            initial_wpm=init_wpm,
            ema_alpha=alpha,
            min_wpm_clamp=min_wpm,
            max_wpm_clamp=max_wpm,
            min_elapsed_seconds=max(0.1, self.min_elapsed_seconds),
            max_chunk_step_delta=max(1, self.max_chunk_step_delta),
            auto_advance_after_pause=bool(self.auto_advance_after_pause),
            checkpoint_overlap_words=(
                None
                if self.checkpoint_overlap_words is None
                else max(0, self.checkpoint_overlap_words)
            ),
            match_threshold=max(40.0, min(self.match_threshold, 100.0)),
            ambiguity_margin=max(0.0, min(self.ambiguity_margin, 30.0)),
            search_lookback_words=max(0, self.search_lookback_words),
            search_lookahead_words=max(1, self.search_lookahead_words),
            tts_voice_id=str(self.tts_voice_id),
            tts_rate_wpm=max(80, min(self.tts_rate_wpm, 350)),
            speak_punctuation=bool(self.speak_punctuation),
            stt_backend=str(self.stt_backend),
            stt_model_size=str(self.stt_model_size),
            stt_device=str(self.stt_device),
            stt_compute_type=str(self.stt_compute_type),
            stt_language=stt_lang,
            model_cache_dir=str(self.model_cache_dir),
            input_device_index=self.input_device_index,
            sample_rate=max(8000, self.sample_rate),
            post_tts_settle_ms=max(0, self.post_tts_settle_ms),
            silence_timeout_ms=max(200, self.silence_timeout_ms),
            max_utterance_seconds=max(1.0, self.max_utterance_seconds),
            save_recordings=bool(self.save_recordings),
            command_aliases={
                str(k): [str(item) for item in v]
                for k, v in aliases.items()
                if isinstance(v, list)
            },
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain dictionary."""
        return asdict(self)


def default_settings_path() -> Path:
    """Return user-local AppData JSON path for PaceWrite settings."""
    local_app_data = os.environ.get("LOCALAPPDATA")
    base = Path(local_app_data) / "PaceWrite" if local_app_data else Path.home() / ".pacewrite"
    return base / "settings.json"
