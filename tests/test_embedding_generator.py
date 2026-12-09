import numpy as np
import pytest

from app.retrieval.embedding_generator import EmbeddingGenerator


@pytest.fixture(scope="module")
def embedding_generator():
    return EmbeddingGenerator()


def test_generate_embeddings(embedding_generator):
    texts = [
        "Artificial intelligence helps machines learn.",
        "Python is a programming language."
    ]

    embeddings = embedding_generator.generate_embeddings(texts)

    assert embeddings.shape == (2, 384)
    assert isinstance(embeddings, np.ndarray)


def test_embeddings_are_normalized(embedding_generator):
    texts = ["Machine learning is a branch of artificial intelligence."]

    embeddings = embedding_generator.generate_embeddings(texts)

    norms = np.linalg.norm(embeddings, axis=1)

    assert np.allclose(norms, 1.0, atol=1e-5)


def test_generate_query_embedding(embedding_generator):
    query = "What is artificial intelligence?"

    embedding = embedding_generator.generate_query_embedding(query)

    assert embedding.shape == (1, 384)
    assert isinstance(embedding, np.ndarray)


def test_empty_text_list(embedding_generator):
    with pytest.raises(ValueError):
        embedding_generator.generate_embeddings([])


def test_empty_query(embedding_generator):
    with pytest.raises(ValueError):
        embedding_generator.generate_query_embedding("   ")