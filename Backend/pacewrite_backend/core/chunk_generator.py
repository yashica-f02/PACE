"""Text tokenization and boundary-respecting chunk generation."""

from __future__ import annotations

import re

from pacewrite_backend.models import Chunk, DocumentToken

_WHITESPACE_TOKEN_RE = re.compile(r"\S+")
_TRAILING_WRAPPER_CHARS = "\"'”’)]}»"
_LEADING_WRAPPER_CHARS = "\"'“‘([{«"
_SENTENCE_END_CHARS = frozenset({".", "!", "?", "।"})
_CLAUSE_PAUSE_CHARS = frozenset({",", ";", ":", "—", "–"})
_NON_BREAKING_ABBREVIATIONS = frozenset({"mr.", "mrs.", "ms.", "dr.", "prof.", "sr.", "jr."})
_PUNCT_STRIP_RE = re.compile(r"[^\w\u0900-\u097F]+", re.UNICODE)

# Natural phrase-break hints so dictation pauses at meaningful clause/phrase boundaries
# rather than stranding determiners or prepositions (e.g., never break after "the" or "to").
_BREAK_BEFORE_WORDS = frozenset(
    {
        "and",
        "but",
        "or",
        "so",
        "yet",
        "because",
        "although",
        "though",
        "while",
        "when",
        "where",
        "which",
        "that",
        "if",
        "since",
        "until",
        "unless",
        "as",
        "than",
        "to",
        "in",
        "on",
        "at",
        "for",
        "with",
        "from",
        "by",
        "into",
        "onto",
        "upon",
        "about",
        "after",
        "before",
        "through",
        "under",
        "over",
        "between",
        "against",
        "during",
        "without",
        "within",
    }
)
_DETERMINERS = frozenset(
    {
        "a",
        "an",
        "the",
        "my",
        "your",
        "his",
        "her",
        "its",
        "our",
        "their",
        "this",
        "that",
        "these",
        "those",
    }
)
_AVOID_ENDING_ON_WORDS = frozenset(
    {
        *_DETERMINERS,
        "of",
        "in",
        "on",
        "at",
        "to",
        "for",
        "with",
        "from",
        "by",
        "into",
        "onto",
        "upon",
        "and",
        "or",
        "but",
        "is",
        "am",
        "are",
        "was",
        "were",
        "be",
        "been",
        "can",
        "could",
        "will",
        "would",
        "shall",
        "should",
        "may",
        "might",
        "must",
        "do",
        "does",
        "did",
        "have",
        "has",
        "had",
        "not",
        "very",
        "too",
    }
)


def normalize_token(text: str) -> str:
    """Normalize a single token or word while keeping alphanumeric and Devanagari chars."""
    cleaned = _PUNCT_STRIP_RE.sub("", text.casefold())
    return cleaned


def tokenize_document(source_text: str) -> list[DocumentToken]:
    """Tokenize source text into word units preserving punctuation and boundaries."""
    matches = list(_WHITESPACE_TOKEN_RE.finditer(source_text))
    if not matches:
        return []

    tokens: list[DocumentToken] = []
    paragraph_idx = 0
    sentence_idx = 0
    total = len(matches)

    for idx, match in enumerate(matches):
        raw = match.group(0)
        start_char = match.start()
        end_char = match.end()

        stripped_right = raw.rstrip(_TRAILING_WRAPPER_CHARS)
        last_char = stripped_right[-1] if stripped_right else ""
        lower_core = stripped_right.casefold()

        ends_sentence = (
            last_char in _SENTENCE_END_CHARS
            and lower_core not in _NON_BREAKING_ABBREVIATIONS
        )
        has_clause_pause = last_char in _CLAUSE_PAUSE_CHARS

        ends_paragraph = False
        if idx == total - 1:
            ends_paragraph = True
        else:
            gap = source_text[end_char : matches[idx + 1].start()]
            if "\n" in gap:
                ends_paragraph = True

        # Paragraph boundary also concludes a sentence for chunking safety.
        if ends_paragraph:
            ends_sentence_effective = True
        else:
            ends_sentence_effective = ends_sentence

        norm = normalize_token(raw.strip(_LEADING_WRAPPER_CHARS + _TRAILING_WRAPPER_CHARS))
        tokens.append(
            DocumentToken(
                index=idx,
                raw_text=raw,
                normalized=norm,
                start_char=start_char,
                end_char=end_char,
                paragraph_index=paragraph_idx,
                sentence_index=sentence_idx,
                ends_sentence=ends_sentence_effective,
                ends_paragraph=ends_paragraph,
                has_clause_pause=has_clause_pause,
            )
        )

        if ends_paragraph:
            paragraph_idx += 1
        if ends_sentence_effective:
            sentence_idx += 1

    return tokens


class ChunkGenerator:
    """Splits tokenized text into manageable chunks without splitting words."""

    def __init__(
        self,
        min_chunk_size: int = 2,
        max_chunk_size: int = 12,
        phrase_chunking: bool = True,
    ) -> None:
        if min_chunk_size < 1:
            raise ValueError("min_chunk_size must be >= 1")
        if max_chunk_size < min_chunk_size:
            raise ValueError("max_chunk_size must be >= min_chunk_size")
        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size
        self.phrase_chunking = bool(phrase_chunking)

    def generate_next_chunk(
        self,
        tokens: list[DocumentToken],
        source_text: str,
        start_word_index: int,
        target_size: int,
        chunk_id: int = 0,
    ) -> Chunk | None:
        """Build the next chunk starting at start_word_index."""
        total_tokens = len(tokens)
        if start_word_index < 0 or start_word_index >= total_tokens:
            return None

        clamped_target = max(self.min_chunk_size, min(target_size, self.max_chunk_size))
        current_para = tokens[start_word_index].paragraph_index

        # Never cross a paragraph boundary within a single chunk.
        para_end = start_word_index
        while (
            para_end + 1 < total_tokens
            and tokens[para_end + 1].paragraph_index == current_para
            and (para_end + 1 - start_word_index) < self.max_chunk_size
        ):
            para_end += 1

        available_in_window = para_end - start_word_index + 1
        if available_in_window <= 1:
            chosen_count = 1
        elif available_in_window < self.min_chunk_size:
            chosen_count = available_in_window
        else:
            chosen_count = self._select_boundary_count(
                tokens=tokens,
                start_idx=start_word_index,
                available=available_in_window,
                target=clamped_target,
            )

        end_word_index = start_word_index + chosen_count
        first_tok = tokens[start_word_index]
        last_tok = tokens[end_word_index - 1]
        chunk_text = source_text[first_tok.start_char : last_tok.end_char]

        return Chunk(
            chunk_id=chunk_id,
            start_word_index=start_word_index,
            end_word_index=end_word_index,
            start_char=first_tok.start_char,
            end_char=last_tok.end_char,
            text=chunk_text,
            word_count=chosen_count,
            ends_sentence=last_tok.ends_sentence,
            ends_paragraph=last_tok.ends_paragraph,
        )

    def _select_boundary_count(
        self,
        tokens: list[DocumentToken],
        start_idx: int,
        available: int,
        target: int,
    ) -> int:
        """Choose word count honoring sentence, clause, and natural English phrase breaks."""
        if not self.phrase_chunking:
            return min(available, target)

        # 1. Prefer ending at a complete sentence near or slightly beyond target (up to available).
        sentence_limit = min(available, max(target + 2, min(available, self.max_chunk_size)))
        sentence_candidates: list[int] = []
        for count in range(self.min_chunk_size, sentence_limit + 1):
            if tokens[start_idx + count - 1].ends_sentence:
                sentence_candidates.append(count)

        if sentence_candidates:
            near_sentence = [
                c
                for c in sentence_candidates
                if c <= target + 1
                or (
                    c <= target + 2
                    and tokens[start_idx + c - 1].raw_text.rstrip(_TRAILING_WRAPPER_CHARS).endswith(
                        (".", "!", "?", "।")
                    )
                )
            ]
            if near_sentence:
                return min(near_sentence, key=lambda c: (abs(c - target), -c))

        # 2. Prefer a clause punctuation boundary near target: [min .. min(available, target+3)].
        clause_min = max(self.min_chunk_size, target - 2)
        clause_max = min(available, target + 3)
        clause_candidates: list[int] = []
        for count in range(clause_min, clause_max + 1):
            if tokens[start_idx + count - 1].has_clause_pause:
                clause_candidates.append(count)

        if clause_candidates:
            return min(clause_candidates, key=lambda c: (abs(c - target), -c))

        if available <= target:
            return available

        # 3. Score natural English phrase boundaries (prepositions, subordinators,
        #    completed determiner+noun phrases) while avoiding dangling endings or fragments.
        phrase_min = max(self.min_chunk_size, target - 2)
        phrase_max = min(available - 1, target + 3)
        best_count: int | None = None
        best_score: float = -1e9

        for count in range(phrase_min, phrase_max + 1):
            last_tok = tokens[start_idx + count - 1]
            next_tok = tokens[start_idx + count]
            prev_tok = tokens[start_idx + count - 2] if count >= 2 else None
            rem = available - count

            if last_tok.normalized in _AVOID_ENDING_ON_WORDS:
                continue

            score = 0.0
            has_phrase_cue = False

            if next_tok.normalized in _BREAK_BEFORE_WORDS:
                # Don't cut right before "and"/"or" if only 1-2 words follow it (e.g. "and write").
                if next_tok.normalized in ("and", "or") and rem < max(3, self.min_chunk_size):
                    score -= 25.0
                else:
                    score += 40.0
                    has_phrase_cue = True

            # Complete determiner + noun/head word (e.g. "the app", "this file")
            if (
                prev_tok is not None
                and prev_tok.normalized in _DETERMINERS
                and rem >= self.min_chunk_size
            ):
                score += 32.0
                has_phrase_cue = True

            if not has_phrase_cue:
                continue

            if rem < self.min_chunk_size:
                score -= 20.0
            score -= abs(count - target) * 2.5

            if score > best_score or (score == best_score and best_count is not None and count > best_count):
                best_score = score
                best_count = count

        if best_count is not None and best_score > 0.0:
            return best_count

        # 4. Fallback near target while stepping +/-1 to avoid ending on dangling function words.
        fallback = min(available, target)
        if fallback < available and tokens[start_idx + fallback - 1].normalized in _AVOID_ENDING_ON_WORDS:
            if fallback + 1 <= available and tokens[start_idx + fallback].normalized not in _AVOID_ENDING_ON_WORDS:
                return fallback + 1
            if fallback - 1 >= self.min_chunk_size and tokens[start_idx + fallback - 2].normalized not in _AVOID_ENDING_ON_WORDS:
                return fallback - 1
        return fallback

    def generate_all_chunks(
        self,
        source_text: str,
        target_size: int,
    ) -> list[Chunk]:
        """Generate sequential chunks covering the full document."""
        tokens = tokenize_document(source_text)
        chunks: list[Chunk] = []
        cursor = 0
        chunk_id = 0
        while cursor < len(tokens):
            chunk = self.generate_next_chunk(
                tokens=tokens,
                source_text=source_text,
                start_word_index=cursor,
                target_size=target_size,
                chunk_id=chunk_id,
            )
            if chunk is None:
                break
            chunks.append(chunk)
            cursor = chunk.end_word_index
            chunk_id += 1
        return chunks
