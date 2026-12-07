"""Adaptive writing-speed estimator and chunk-size controller."""

from __future__ import annotations

from dataclasses import dataclass

from config import PaceWriteConfig


@dataclass(frozen=True)
class PaceUpdate:
    """Result of evaluating a checkpoint for adaptive chunk sizing."""

    instant_wpm: float | None
    smoothed_wpm: float
    recommended_chunk_size: int
    adaptive_enabled: bool
    updated: bool


class AdaptiveController:
    """Estimates writing speed (WPM) from newly confirmed words and adjusts chunk size."""

    def __init__(self, config: PaceWriteConfig | None = None) -> None:
        cfg = (config or PaceWriteConfig()).validated()
        self._min_chunk_size = cfg.min_chunk_size
        self._max_chunk_size = cfg.max_chunk_size
        self._target_chunk_seconds = cfg.target_chunk_seconds
        self._adaptive_enabled = cfg.adaptive_chunking
        self._fixed_chunk_size = cfg.fixed_chunk_size
        self._ema_alpha = cfg.ema_alpha
        self._min_wpm = cfg.min_wpm_clamp
        self._max_wpm = cfg.max_wpm_clamp
        self._min_elapsed_seconds = cfg.min_elapsed_seconds
        self._max_step_delta = cfg.max_chunk_step_delta

        self._smoothed_wpm: float = cfg.initial_wpm
        self._current_chunk_size: int = (
            cfg.initial_chunk_size if cfg.adaptive_chunking else cfg.fixed_chunk_size
        )
        self._checkpoint_count: int = 0

    @property
    def smoothed_wpm(self) -> float:
        """Current smoothed writing speed estimate in words per minute."""
        return self._smoothed_wpm

    @property
    def current_chunk_size(self) -> int:
        """Current target chunk size in words."""
        if not self._adaptive_enabled:
            return self._fixed_chunk_size
        return self._current_chunk_size

    @property
    def adaptive_enabled(self) -> bool:
        """Whether automatic chunk-size adaptation is enabled."""
        return self._adaptive_enabled

    @property
    def checkpoint_count(self) -> int:
        """Number of valid forward checkpoints incorporated into the estimate."""
        return self._checkpoint_count

    def set_adaptive_mode(self, enabled: bool, fixed_chunk_size: int | None = None) -> int:
        """Enable or disable adaptive chunking and optionally update fixed size."""
        self._adaptive_enabled = bool(enabled)
        if fixed_chunk_size is not None:
            self._fixed_chunk_size = max(
                self._min_chunk_size, min(fixed_chunk_size, self._max_chunk_size)
            )
        return self.current_chunk_size

    def record_checkpoint(
        self,
        newly_confirmed_words: int,
        elapsed_seconds: float,
    ) -> PaceUpdate:
        """Update WPM estimate using only newly confirmed words and return chunk target."""
        if newly_confirmed_words <= 0 or elapsed_seconds < self._min_elapsed_seconds:
            return PaceUpdate(
                instant_wpm=None,
                smoothed_wpm=self._smoothed_wpm,
                recommended_chunk_size=self.current_chunk_size,
                adaptive_enabled=self._adaptive_enabled,
                updated=False,
            )

        raw_wpm = (newly_confirmed_words / elapsed_seconds) * 60.0
        clamped_wpm = max(self._min_wpm, min(raw_wpm, self._max_wpm))

        self._smoothed_wpm = (
            self._ema_alpha * clamped_wpm
            + (1.0 - self._ema_alpha) * self._smoothed_wpm
        )
        self._checkpoint_count += 1

        if self._adaptive_enabled:
            ideal_words = round((self._smoothed_wpm / 60.0) * self._target_chunk_seconds)
            bounded = max(self._min_chunk_size, min(ideal_words, self._max_chunk_size))
            delta = bounded - self._current_chunk_size
            if delta > self._max_step_delta:
                bounded = self._current_chunk_size + self._max_step_delta
            elif delta < -self._max_step_delta:
                bounded = self._current_chunk_size - self._max_step_delta
            self._current_chunk_size = bounded

        return PaceUpdate(
            instant_wpm=raw_wpm,
            smoothed_wpm=self._smoothed_wpm,
            recommended_chunk_size=self.current_chunk_size,
            adaptive_enabled=self._adaptive_enabled,
            updated=True,
        )

    def record_slowdown(self, factor: float = 0.85) -> PaceUpdate:
        """Slow down WPM estimate and shrink chunk size when writer interrupts behind."""
        bounded_factor = max(0.5, min(float(factor), 0.98))
        self._smoothed_wpm = max(self._min_wpm, self._smoothed_wpm * bounded_factor)
        if self._adaptive_enabled:
            ideal_words = round((self._smoothed_wpm / 60.0) * self._target_chunk_seconds)
            stepped_down = min(self._current_chunk_size - 1, ideal_words)
            self._current_chunk_size = max(
                self._min_chunk_size, min(stepped_down, self._max_chunk_size)
            )
        return PaceUpdate(
            instant_wpm=None,
            smoothed_wpm=self._smoothed_wpm,
            recommended_chunk_size=self.current_chunk_size,
            adaptive_enabled=self._adaptive_enabled,
            updated=True,
        )
