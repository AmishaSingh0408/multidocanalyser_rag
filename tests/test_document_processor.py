import pytest

from app.ingestion.document_processor import process_documents


def test_process_multiple_documents():
    chunks = process_documents("sample_docs")

    assert len(chunks) >= 2

    document_names = {chunk["doc_name"] for chunk in chunks}

    assert "rag_intro.txt" in document_names
    assert "rag_intro.pdf" in document_names

    for chunk in chunks:
        assert "doc_name" in chunk
        assert "chunk_id" in chunk
        assert "text" in chunk
        assert len(chunk["text"]) > 0


def test_process_documents_with_custom_chunk_size():
    chunks = process_documents(
        "sample_docs",
        chunk_size=10,
        overlap=2
    )

    assert len(chunks) > 2


def test_missing_directory():
    with pytest.raises(FileNotFoundError):
        process_documents("non_existing_folder")