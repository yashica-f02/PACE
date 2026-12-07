"""Core domain modules for PaceWrite Backend."""

from pacewrite_backend.core.adaptive_controller import AdaptiveController, PaceUpdate
from pacewrite_backend.core.chunk_generator import ChunkGenerator, tokenize_document
from pacewrite_backend.core.progress_tracker import ProgressTracker
from pacewrite_backend.core.reading_engine import EngineCallbacks, ReadingEngine
from pacewrite_backend.core.state_manager import (
    ConcurrencyGuardError,
    InvalidStateTransitionError,
    StateManager,
)
from pacewrite_backend.core.text_matcher import (
    MatchCandidate,
    MatchResult,
    MatchStatus,
    TextMatcher,
)

__all__ = [
    "AdaptiveController",
    "ChunkGenerator",
    "ConcurrencyGuardError",
    "EngineCallbacks",
    "InvalidStateTransitionError",
    "MatchCandidate",
    "MatchResult",
    "MatchStatus",
    "PaceUpdate",
    "ProgressTracker",
    "ReadingEngine",
    "StateManager",
    "TextMatcher",
    "tokenize_document",
]
