"""Unit tests for text tokenization and boundary-aware ChunkGenerator."""

from __future__ import annotations

from pacewrite_backend.core.chunk_generator import ChunkGenerator, tokenize_document


def test_empty_and_whitespace_input() -> None:
    gen = ChunkGenerator(min_chunk_size=2, max_chunk_size=12)
    assert tokenize_document("") == []
    assert tokenize_document("   \n\t  ") == []
    assert gen.generate_all_chunks("", target_size=4) == []
    assert gen.generate_all_chunks("  \n ", target_size=4) == []


def test_preserves_word_order_punctuation_and_never_splits_words() -> None:
    text = 'Hi, I am writing a well-known "paragraph" today; isn\'t it clear?'
    gen = ChunkGenerator(min_chunk_size=2, max_chunk_size=12)
    chunks = gen.generate_all_chunks(text, target_size=4)

    reconstructed_words = " ".join(c.text for c in chunks).split()
    original_words = text.split()
    assert reconstructed_words == original_words
    assert any("well-known" in c.text for c in chunks)
    assert any("isn't" in c.text for c in chunks)
    assert chunks[-1].text.endswith("clear?")


def test_respects_paragraph_boundaries_without_merging_paragraphs() -> None:
    text = "First paragraph line.\n\nSecond paragraph starts here now."
    gen = ChunkGenerator(min_chunk_size=2, max_chunk_size=12)
    chunks = gen.generate_all_chunks(text, target_size=6)

    assert chunks[0].text == "First paragraph line."
    assert chunks[0].ends_paragraph is True
    assert chunks[1].text.startswith("Second paragraph")
    assert "\n" not in chunks[0].text


def test_single_word_before_paragraph_break_is_isolated() -> None:
    text = "Hello.\nNext paragraph has five words."
    gen = ChunkGenerator(min_chunk_size=2, max_chunk_size=12)
    chunks = gen.generate_all_chunks(text, target_size=4)

    assert chunks[0].text == "Hello."
    assert chunks[0].word_count == 1
    assert chunks[0].ends_paragraph is True
    assert chunks[1].text == "Next paragraph has five words."


def test_prefers_sentence_and_clause_boundaries_near_target() -> None:
    text = "I went home. Then I wrote five clear words quickly."
    gen = ChunkGenerator(min_chunk_size=2, max_chunk_size=12)
    chunks = gen.generate_all_chunks(text, target_size=4)

    assert chunks[0].text == "I went home."
    assert chunks[0].ends_sentence is True

    clause_text = "After lunch, I opened my notebook and started writing carefully."
    clause_chunks = gen.generate_all_chunks(clause_text, target_size=4)
    assert clause_chunks[0].text == "After lunch,"


def test_respects_min_and_max_chunk_bounds() -> None:
    words = [f"word{i}" for i in range(1, 26)]
    text = " ".join(words)
    gen = ChunkGenerator(min_chunk_size=2, max_chunk_size=12)

    chunks_large = gen.generate_all_chunks(text, target_size=20)
    assert all(c.word_count <= 12 for c in chunks_large)
    assert chunks_large[0].word_count == 12

    chunks_small = gen.generate_all_chunks(text, target_size=1)
    assert all(c.word_count >= 2 for c in chunks_small[:-1])
    assert chunks_small[0].word_count == 2


def test_devanagari_danda_sentence_boundary() -> None:
    text = "मैं लिख रहा हूँ। अब अगला वाक्य शुरू होता है।"
    gen = ChunkGenerator(min_chunk_size=2, max_chunk_size=12)
    chunks = gen.generate_all_chunks(text, target_size=4)

    assert chunks[0].text == "मैं लिख रहा हूँ।"
    assert chunks[0].ends_sentence is True


def test_prefers_natural_phrase_breaks_over_dangling_articles() -> None:
    text = "I went to the store to buy fresh apples today."
    gen = ChunkGenerator(min_chunk_size=3, max_chunk_size=12)
    chunks = gen.generate_all_chunks(text, target_size=5)

    # Should break cleanly at "I went to the store" (before "to buy"), not after "the".
    assert chunks[0].text == "I went to the store"
    assert chunks[1].text.startswith("to buy")


def test_splits_prepositions_and_noun_phrases_into_meaningful_chunks() -> None:
    text = "hi, i am testing it to test the app run and write"
    gen = ChunkGenerator(min_chunk_size=3, max_chunk_size=10, phrase_chunking=True)
    chunks = gen.generate_all_chunks(text, target_size=4)
    assert [c.text for c in chunks] == [
        "hi, i am testing it",
        "to test the app",
        "run and write",
    ]

    strict_gen = ChunkGenerator(min_chunk_size=3, max_chunk_size=10, phrase_chunking=False)
    strict_chunks = strict_gen.generate_all_chunks(text, target_size=4)
    assert [c.word_count for c in strict_chunks] == [4, 4, 4]
