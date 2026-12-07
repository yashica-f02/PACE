"""Core domain models and state enumerations for PaceWrite."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class AppState(str, Enum):
    """Explicit application state machine states."""

    READY = "READY"
    LOADING = "LOADING"
    SPEAKING = "SPEAKING"
    LISTENING = "LISTENING"
    TRANSCRIBING = "TRANSCRIBING"
    MATCHING = "MATCHING"
    PAUSED = "PAUSED"
    COMPLETED = "COMPLETED"
    ERROR = "ERROR"


class ProgressMode(str, Enum):
    """How a user utterance or action advances dictation cursors."""

    CHECKPOINT_OVERLAP = "CHECKPOINT_OVERLAP"
    COMPLETED_THROUGH = "COMPLETED_THROUGH"
    MANUAL_NEXT = "MANUAL_NEXT"


@dataclass(frozen=True)
class DocumentToken:
    """Single word token preserving exact source character spans and boundaries."""

    index: int
    raw_text: str
    normalized: str
    start_char: int
    end_char: int
    paragraph_index: int
    sentence_index: int
    ends_sentence: bool = False
    ends_paragraph: bool = False
    has_clause_pause: bool = False


@dataclass(frozen=True)
class Chunk:
    """Contiguous slice of original text generated for TTS playback."""

    chunk_id: int
    start_word_index: int
    end_word_index: int  # Exclusive word index
    start_char: int
    end_char: int
    text: str
    word_count: int
    ends_sentence: bool = False
    ends_paragraph: bool = False


@dataclass(frozen=True)
class CursorSnapshot:
    """Immutable view of the three independent dictation cursors."""

    playback_cursor: int
    confirmed_cursor: int
    resume_cursor: int
    total_words: int
    newly_confirmed_words: int = 0
    mode: ProgressMode | None = None
    confirmed_char_end: int = 0

    @property
    def progress_ratio(self) -> float:
        """Confirmed progress fraction in [0.0, 1.0]."""
        if self.total_words <= 0:
            return 0.0
        return min(1.0, max(0.0, self.confirmed_cursor / self.total_words))


@dataclass(frozen=True)
class STTResult:
    """Structured speech-to-text recognition output."""

    transcript: str = ""
    language: str | None = None
    confidence: float | None = None
    avg_logprob: float | None = None
    no_speech_prob: float | None = None
    error: str | None = None

    @property
    def has_text(self) -> bool:
        """Return True if non-empty transcript was recognized without error."""
        return self.error is None and bool(self.transcript.strip())


@dataclass(frozen=True)
class VoiceInfo:
    """Metadata describing an installed TTS voice."""

    voice_id: str
    name: str
    languages: list[str] = field(default_factory=list)
