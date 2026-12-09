
import faiss
import numpy as np


class VectorStore:
    """
    Store document embeddings and retrieve relevant chunks using FAISS.
    """

    def __init__(self):
        self.index = None
        self.documents = []

    def build_index(self, embeddings: np.ndarray, documents: list[dict]):
        """
        Build a FAISS index from document embeddings.
        """

        if len(documents) == 0:
            raise ValueError("Documents cannot be empty.")

        if embeddings.ndim != 2:
            raise ValueError("Embeddings must be a 2D array.")

        if len(embeddings) != len(documents):
            raise ValueError("Number of embeddings must match documents.")

        if embeddings.shape[1] == 0:
            raise ValueError("Embedding dimension cannot be zero.")

        if not np.isfinite(embeddings).all():
            raise ValueError("Embeddings must contain only finite values.")

        embeddings = np.ascontiguousarray(
            embeddings.astype("float32")
        )

        faiss.normalize_L2(embeddings)

        dimension = embeddings.shape[1]

        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(embeddings)

        self.documents = documents

    def search(self, query_embedding: np.ndarray, top_k: int = 3) -> list[dict]:
        """
        Retrieve the top-K most similar document chunks.
        """

        if self.index is None:
            raise ValueError("FAISS index has not been built.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        if query_embedding.ndim != 2:
            raise ValueError("Query embedding must be a 2D array.")

        if query_embedding.shape[1] != self.index.d:
            raise ValueError("Query embedding dimension does not match index.")

        if not np.isfinite(query_embedding).all():
            raise ValueError("Query embedding must contain only finite values.")

        query_embedding = np.ascontiguousarray(
            query_embedding.astype("float32")
        )

        faiss.normalize_L2(query_embedding)

        actual_k = min(top_k, self.index.ntotal)

        scores, indices = self.index.search(query_embedding, actual_k)

        results = []

        for score, index in zip(scores[0], indices[0]):
            if index == -1:
                continue

            result = self.documents[index].copy()
            result["score"] = float(score)

            results.append(result)

        return results
