import pytest

from app.ingestion.text_chunker import chunk_text


def test_chunk_text_basic():
    text = " ".join([f"word{i}" for i in range(450)])

    chunks = chunk_text(text, chunk_size=200, overlap=50)

    assert len(chunks) == 3
    assert len(chunks[0].split()) == 200
    assert len(chunks[1].split()) == 200
    assert len(chunks[2].split()) == 150


def test_chunk_overlap():
    text = " ".join([f"word{i}" for i in range(250)])

    chunks = chunk_text(text, chunk_size=200, overlap=50)

    first_chunk_words = chunks[0].split()
    second_chunk_words = chunks[1].split()

    assert first_chunk_words[-50:] == second_chunk_words[:50]


def test_chunk_short_text():
    text = "This is a short document."

    chunks = chunk_text(text)

    assert len(chunks) == 1
    assert chunks[0] == text


def test_invalid_chunk_size():
    with pytest.raises(ValueError):
        chunk_text("Some text", chunk_size=0)


def test_invalid_overlap():
    with pytest.raises(ValueError):
        chunk_text("Some text", chunk_size=100, overlap=100)
        