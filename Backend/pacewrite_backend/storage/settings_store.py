"""Local JSON settings persistence for PaceWrite."""

from __future__ import annotations

import json
from dataclasses import fields
from pathlib import Path
from typing import Any

from config import PaceWriteConfig, default_command_aliases, default_settings_path


class SettingsStoreError(RuntimeError):
    """Raised when settings cannot be parsed or written."""


class SettingsStore:
    """Reads and writes PaceWriteConfig to a local JSON file."""

    def __init__(self, path: Path | str | None = None) -> None:
        self._path = Path(path) if path is not None else default_settings_path()

    @property
    def path(self) -> Path:
        """Return the resolved settings file path."""
        return self._path

    def load(self) -> PaceWriteConfig:
        """Load configuration from JSON, returning defaults if file does not exist."""
        if not self._path.exists():
            return PaceWriteConfig().validated()

        try:
            raw_text = self._path.read_text(encoding="utf-8")
            data = json.loads(raw_text)
        except (OSError, json.JSONDecodeError) as exc:
            raise SettingsStoreError(
                f"Failed to load settings from '{self._path}': {exc}"
            ) from exc

        if not isinstance(data, dict):
            raise SettingsStoreError(
                f"Invalid settings root in '{self._path}': expected JSON object."
            )

        valid_keys = {f.name for f in fields(PaceWriteConfig)}
        filtered: dict[str, Any] = {k: v for k, v in data.items() if k in valid_keys}

        # Migrate v1 settings (written before config_version=2) cleanly while
        # preserving user choices such as voice_id, tts_rate_wpm, and model size.
        if int(data.get("config_version", 1)) < 2:
            if filtered.get("initial_chunk_size") == 4:
                filtered["initial_chunk_size"] = 7
            if filtered.get("fixed_chunk_size") == 4:
                filtered["fixed_chunk_size"] = 7
            if filtered.get("min_chunk_size") == 2:
                filtered["min_chunk_size"] = 3
            if filtered.get("initial_wpm") == 30.0:
                filtered["initial_wpm"] = 45.0
            if filtered.get("checkpoint_overlap_words") is None and "checkpoint_overlap_words" in filtered:
                filtered["checkpoint_overlap_words"] = 1
            if filtered.get("search_lookback_words") == 6:
                filtered["search_lookback_words"] = 12
            if filtered.get("search_lookahead_words") == 12:
                filtered["search_lookahead_words"] = 1
            if filtered.get("silence_timeout_ms") == 1200:
                filtered["silence_timeout_ms"] = 900
            defaults = default_command_aliases()
            existing_aliases = filtered.get("command_aliases")
            if isinstance(existing_aliases, dict):
                merged = {k: list(v) for k, v in defaults.items()}
                for k, v in existing_aliases.items():
                    if isinstance(v, list):
                        combined = list(dict.fromkeys([*merged.get(k, []), *v]))
                        merged[k] = combined
                filtered["command_aliases"] = merged
            filtered["config_version"] = 2

        if int(data.get("config_version", 1)) < 3:
            # Unlock legacy rigid min == max configs (e.g. min=4, max=4) so natural
            # phrase-aware chunking can follow prepositions and clauses smoothly.
            if (
                "min_chunk_size" in filtered
                and "max_chunk_size" in filtered
                and filtered["min_chunk_size"] == filtered["max_chunk_size"]
            ):
                pinned = int(filtered["min_chunk_size"])
                filtered["min_chunk_size"] = min(pinned, 3)
                filtered["max_chunk_size"] = max(pinned, 10)
            filtered["config_version"] = 3

        return PaceWriteConfig(**filtered).validated()

    def save(self, config: PaceWriteConfig) -> PaceWriteConfig:
        """Validate and persist configuration to JSON atomically."""
        sanitized = config.validated()
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self._path.with_suffix(self._path.suffix + ".tmp")
            tmp_path.write_text(
                json.dumps(sanitized.to_dict(), indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            tmp_path.replace(self._path)
        except OSError as exc:
            raise SettingsStoreError(
                f"Failed to save settings to '{self._path}': {exc}"
            ) from exc
        return sanitized
