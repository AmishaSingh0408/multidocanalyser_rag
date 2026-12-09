import numpy as np
import pytest

from app.retrieval.vector_store import VectorStore


@pytest.fixture
def sample_vector_store():
    documents = [
        {"doc_name": "ai.txt", "chunk_id": 0, "text": "Artificial intelligence"},
        {"doc_name": "python.txt", "chunk_id": 0, "text": "Python programming"},
        {"doc_name": "ml.txt", "chunk_id": 0, "text": "Machine learning"}
    ]

    embeddings = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.8, 0.2, 0.0]
    ], dtype=np.float32)

    store = VectorStore()
    store.build_index(embeddings, documents)

    return store


def test_build_index(sample_vector_store):
    assert sample_vector_store.index is not None
    assert sample_vector_store.index.ntotal == 3


def test_search_returns_top_k(sample_vector_store):
    query = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)

    results = sample_vector_store.search(query, top_k=2)

    assert len(results) == 2
    assert results[0]["doc_name"] == "ai.txt"
    assert results[1]["doc_name"] == "ml.txt"


def test_search_returns_similarity_score(sample_vector_store):
    query = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)

    results = sample_vector_store.search(query, top_k=1)

    assert "score" in results[0]
    assert results[0]["score"] == pytest.approx(1.0)


def test_search_before_building_index():
    store = VectorStore()
    query = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)

    with pytest.raises(ValueError):
        store.search(query)


def test_invalid_top_k(sample_vector_store):
    query = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)

    with pytest.raises(ValueError):
        sample_vector_store.search(query, top_k=0)


def test_empty_documents():
    store = VectorStore()
    embeddings = np.array([], dtype=np.float32).reshape(0, 3)

    with pytest.raises(ValueError):
        store.build_index(embeddings, [])


def test_mismatched_embeddings_and_documents():
    store = VectorStore()

    embeddings = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    documents = [
        {"doc_name": "ai.txt", "chunk_id": 0, "text": "Artificial intelligence"},
        {"doc_name": "python.txt", "chunk_id": 0, "text": "Python programming"}
    ]

    with pytest.raises(ValueError):
        store.build_index(embeddings, documents)