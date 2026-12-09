
from unittest.mock import patch

import pytest

from app.retrieval.retrieval_pipeline import RetrievalPipeline


@pytest.fixture
def pipeline():
    rag = RetrievalPipeline()
    rag.documents = [{"text": "Sample document"}]
    return rag


def test_retrieve_returns_relevant_chunks(pipeline):
    mock_results = [
        {"doc_name": "rag_intro.txt", "text": "RAG explanation", "score": 0.65},
        {"doc_name": "rag_intro.pdf", "text": "PDF processing", "score": 0.75},
    ]

    with patch.object(
        pipeline.embedding_generator,
        "generate_query_embedding",
        return_value=[0.1, 0.2]
    ), patch.object(
        pipeline.vector_store,
        "search",
        return_value=mock_results
    ):
        results = pipeline.retrieve("What is RAG?")

    assert len(results) == 2


def test_retrieve_filters_irrelevant_chunks(pipeline):
    mock_results = [
        {"doc_name": "rag_intro.txt", "text": "Relevant content", "score": 0.65},
        {"doc_name": "rag_intro.pdf", "text": "Weak match", "score": 0.20},
    ]

    with patch.object(
        pipeline.embedding_generator,
        "generate_query_embedding",
        return_value=[0.1, 0.2]
    ), patch.object(
        pipeline.vector_store,
        "search",
        return_value=mock_results
    ):
        results = pipeline.retrieve("What is RAG?")

    assert len(results) == 1
    assert results[0]["doc_name"] == "rag_intro.txt"


def test_retrieve_returns_empty_for_unrelated_query(pipeline):
    mock_results = [
        {"doc_name": "rag_intro.txt", "text": "RAG explanation", "score": -0.07},
        {"doc_name": "rag_intro.pdf", "text": "PDF processing", "score": -0.03},
    ]

    with patch.object(
        pipeline.embedding_generator,
        "generate_query_embedding",
        return_value=[0.1, 0.2]
    ), patch.object(
        pipeline.vector_store,
        "search",
        return_value=mock_results
    ):
        results = pipeline.retrieve("Who founded ISRO?")

    assert results == []


def test_retrieve_supports_custom_threshold(pipeline):
    mock_results = [
        {"doc_name": "rag_intro.txt", "text": "Content A", "score": 0.65},
        {"doc_name": "rag_intro.pdf", "text": "Content B", "score": 0.45},
    ]

    with patch.object(
        pipeline.embedding_generator,
        "generate_query_embedding",
        return_value=[0.1, 0.2]
    ), patch.object(
        pipeline.vector_store,
        "search",
        return_value=mock_results
    ):
        results = pipeline.retrieve(
            "What is RAG?",
            score_threshold=0.60
        )

    assert len(results) == 1
    assert results[0]["score"] == 0.65


def test_retrieve_rejects_invalid_threshold(pipeline):
    with pytest.raises(ValueError, match="Score threshold"):
        pipeline.retrieve("What is RAG?", score_threshold=1.5)


def test_retrieve_rejects_empty_query(pipeline):
    with pytest.raises(ValueError, match="Query cannot be empty"):
        pipeline.retrieve("   ")
