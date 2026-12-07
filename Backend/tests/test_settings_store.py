"""Unit tests for local JSON SettingsStore and PaceWriteConfig validation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from config import PaceWriteConfig, default_settings_path
from pacewrite_backend.storage import SettingsStore, SettingsStoreError


def test_default_settings_path_uses_local_appdata(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    assert default_settings_path() == tmp_path / "PaceWrite" / "settings.json"


def test_load_missing_file_returns_validated_defaults(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / "missing_settings.json")
    cfg = store.load()

    assert cfg.initial_chunk_size == 7
    assert cfg.min_chunk_size == 3
    assert cfg.max_chunk_size == 12
    assert cfg.search_lookback_words == 12
    assert cfg.search_lookahead_words == 1
    assert cfg.target_chunk_seconds == 8.0
    assert cfg.save_recordings is False
    assert cfg.stt_compute_type == "int8"
    assert cfg.stt_language == "en"


def test_save_and_load_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "settings.json"
    store = SettingsStore(path)
    original = PaceWriteConfig(
        initial_chunk_size=6,
        adaptive_chunking=False,
        fixed_chunk_size=5,
        tts_rate_wpm=185,
        stt_model_size="base",
        checkpoint_overlap_words=1,
    )
    saved = store.save(original)
    loaded = store.load()

    assert path.exists()
    assert saved == loaded
    assert loaded.initial_chunk_size == 6
    assert loaded.adaptive_chunking is False
    assert loaded.fixed_chunk_size == 5
    assert loaded.tts_rate_wpm == 185
    assert loaded.checkpoint_overlap_words == 1


def test_invalid_bounds_are_sanitized_on_save_and_load(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    path.write_text(
        json.dumps(
            {
                "min_chunk_size": 0,
                "max_chunk_size": 999,
                "initial_chunk_size": 100,
                "ema_alpha": 5.0,
                "tts_rate_wpm": 10,
                "unknown_extra_key": "ignored",
            }
        ),
        encoding="utf-8",
    )
    cfg = SettingsStore(path).load()

    assert cfg.min_chunk_size == 1
    assert cfg.max_chunk_size == 30
    assert cfg.initial_chunk_size == 30
    assert cfg.ema_alpha == 1.0
    assert cfg.tts_rate_wpm == 80


def test_corrupt_json_raises_settings_store_error(tmp_path: Path) -> None:
    path = tmp_path / "broken.json"
    path.write_text("{not valid json", encoding="utf-8")

    with pytest.raises(SettingsStoreError):
        SettingsStore(path).load()


def test_v2_rigid_min_max_migrates_to_phrase_range(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    path.write_text(
        json.dumps(
            {
                "config_version": 2,
                "initial_chunk_size": 4,
                "min_chunk_size": 4,
                "max_chunk_size": 4,
                "fixed_chunk_size": 4,
            }
        ),
        encoding="utf-8",
    )
    cfg = SettingsStore(path).load()
    assert cfg.config_version == 3
    assert cfg.min_chunk_size == 3
    assert cfg.max_chunk_size == 10
    assert cfg.phrase_chunking is True
