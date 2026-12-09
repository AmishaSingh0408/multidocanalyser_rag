
from unittest.mock import patch

import pytest

from app.generation.rag_pipeline import RAGPipeline


@pytest.fixture
def pipeline():
    return RAGPipeline()


def test_ask_returns_answer_and_sources(pipeline):
    mock_chunks = [
        {
            "doc_name": "rag_intro.txt",
            "text": "RAG combines retrieval and generation.",
            "score": 0.65
        }
    ]

    with patch.object(
        pipeline.retrieval_pipeline,
        "retrieve",
        return_value=mock_chunks
    ) as mock_retrieve, patch.object(
        pipeline.llm_generator,
        "generate_answer",
        return_value="RAG combines retrieval and generation."
    ) as mock_generate:

        result = pipeline.ask("What is RAG?")

    assert result["answer"] == "RAG combines retrieval and generation."
    assert result["sources"] == ["rag_intro.txt"]
    assert result["retrieved_chunks"] == mock_chunks

    mock_retrieve.assert_called_once_with(
        "What is RAG?",
        top_k=3,
        score_threshold=0.30
    )

    mock_generate.assert_called_once_with(
        "What is RAG?",
        mock_chunks
    )


def test_ask_returns_empty_sources_when_no_relevant_chunks(pipeline):
    with patch.object(
        pipeline.retrieval_pipeline,
        "retrieve",
        return_value=[]
    ), patch.object(
        pipeline.llm_generator,
        "generate_answer",
        return_value="I don't know based on the provided documents."
    ) as mock_generate:

        result = pipeline.ask("Who founded ISRO?")

    assert result["answer"] == "I don't know based on the provided documents."
    assert result["sources"] == []
    assert result["retrieved_chunks"] == []

    mock_generate.assert_called_once_with(
        "Who founded ISRO?",
        []
    )


def test_ask_removes_duplicate_source_names(pipeline):
    mock_chunks = [
        {"doc_name": "rag_intro.txt", "text": "Chunk 1", "score": 0.65},
        {"doc_name": "rag_intro.txt", "text": "Chunk 2", "score": 0.60},
        {"doc_name": "rag_intro.pdf", "text": "Chunk 3", "score": 0.75}
    ]

    with patch.object(
        pipeline.retrieval_pipeline,
        "retrieve",
        return_value=mock_chunks
    ), patch.object(
        pipeline.llm_generator,
        "generate_answer",
        return_value="RAG explanation."
    ):
        result = pipeline.ask("What is RAG?")

    assert result["sources"] == ["rag_intro.txt", "rag_intro.pdf"]


def test_ask_rejects_empty_query(pipeline):
    with pytest.raises(ValueError, match="Query cannot be empty"):
        pipeline.ask("   ")


def test_ask_supports_custom_score_threshold():
    pipeline = RAGPipeline(score_threshold=0.60)

    with patch.object(
        pipeline.retrieval_pipeline,
        "retrieve",
        return_value=[]
    ) as mock_retrieve, patch.object(
        pipeline.llm_generator,
        "generate_answer",
        return_value="I don't know based on the provided documents."
    ):
        pipeline.ask("Who founded ISRO?")

    mock_retrieve.assert_called_once_with(
        "Who founded ISRO?",
        top_k=3,
        score_threshold=0.60
    )
