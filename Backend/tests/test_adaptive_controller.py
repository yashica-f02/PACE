"""Unit tests for AdaptiveController WPM estimation and chunk-size control."""

from __future__ import annotations

import pytest

from config import PaceWriteConfig
from pacewrite_backend.core.adaptive_controller import AdaptiveController


def test_wpm_formula_uses_only_newly_confirmed_words() -> None:
    cfg = PaceWriteConfig(
        initial_wpm=30.0,
        ema_alpha=0.5,
        initial_chunk_size=4,
        min_chunk_size=2,
        max_chunk_size=12,
        target_chunk_seconds=8.0,
    )
    ctrl = AdaptiveController(cfg)

    # 5 newly confirmed words in 10s => 30 WPM
    update = ctrl.record_checkpoint(newly_confirmed_words=5, elapsed_seconds=10.0)
    assert update.updated is True
    assert update.instant_wpm == pytest.approx(30.0)
    assert update.smoothed_wpm == pytest.approx(30.0)
    assert update.recommended_chunk_size == 4

    # Repeated overlap (0 newly confirmed words) must NOT modify WPM or count
    no_op = ctrl.record_checkpoint(newly_confirmed_words=0, elapsed_seconds=12.0)
    assert no_op.updated is False
    assert no_op.instant_wpm is None
    assert ctrl.checkpoint_count == 1


def test_too_short_elapsed_time_is_ignored() -> None:
    ctrl = AdaptiveController(PaceWriteConfig(min_elapsed_seconds=0.5))
    res = ctrl.record_checkpoint(newly_confirmed_words=3, elapsed_seconds=0.2)
    assert res.updated is False
    assert ctrl.checkpoint_count == 0


def test_slow_writing_reduces_chunk_size_smoothly_within_bounds() -> None:
    cfg = PaceWriteConfig(
        initial_wpm=30.0,
        initial_chunk_size=6,
        min_chunk_size=2,
        max_chunk_size=12,
        target_chunk_seconds=8.0,
        ema_alpha=0.4,
        max_chunk_step_delta=2,
    )
    ctrl = AdaptiveController(cfg)

    # Very slow writing: 2 words in 15s => 8 WPM -> ideal ~ 1 word, clamped to min=2
    first = ctrl.record_checkpoint(newly_confirmed_words=2, elapsed_seconds=15.0)
    assert first.updated is True
    # Step delta guard keeps chunk size from jumping > 2 in a single checkpoint
    assert first.recommended_chunk_size >= 4
    assert first.recommended_chunk_size <= 6

    for _ in range(8):
        latest = ctrl.record_checkpoint(newly_confirmed_words=2, elapsed_seconds=15.0)

    assert latest.recommended_chunk_size == 2


def test_fast_writing_increases_chunk_size_up_to_max() -> None:
    cfg = PaceWriteConfig(
        initial_wpm=30.0,
        initial_chunk_size=4,
        min_chunk_size=2,
        max_chunk_size=12,
        target_chunk_seconds=8.0,
        ema_alpha=0.5,
        max_wpm_clamp=100.0,
        max_chunk_step_delta=2,
    )
    ctrl = AdaptiveController(cfg)

    # 12 words in 7.5s = 96 WPM -> 96 * 8 / 60 = 12.8 words -> clamped to max_chunk_size=12
    for _ in range(10):
        latest = ctrl.record_checkpoint(newly_confirmed_words=12, elapsed_seconds=7.5)

    assert latest.recommended_chunk_size == 12


def test_manual_fixed_mode_ignores_adaptive_chunk_sizing() -> None:
    cfg = PaceWriteConfig(adaptive_chunking=False, fixed_chunk_size=5)
    ctrl = AdaptiveController(cfg)

    update = ctrl.record_checkpoint(newly_confirmed_words=12, elapsed_seconds=8.0)
    assert update.updated is True
    assert update.adaptive_enabled is False
    assert update.recommended_chunk_size == 5

    assert ctrl.set_adaptive_mode(enabled=False, fixed_chunk_size=3) == 3
    assert ctrl.set_adaptive_mode(enabled=False, fixed_chunk_size=99) == 12


def test_slowdown_on_backward_interrupt_reduces_wpm_and_chunk_size() -> None:
    cfg = PaceWriteConfig(
        initial_wpm=40.0,
        initial_chunk_size=6,
        min_chunk_size=3,
        max_chunk_size=12,
        min_wpm_clamp=5.0,
    )
    ctrl = AdaptiveController(cfg)
    slowed = ctrl.record_slowdown(factor=0.8)
    assert slowed.updated is True
    assert slowed.smoothed_wpm == pytest.approx(32.0)
    assert slowed.recommended_chunk_size <= 5
    assert slowed.recommended_chunk_size >= 3
