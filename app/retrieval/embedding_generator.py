
from sentence_transformers import SentenceTransformer


class EmbeddingGenerator:
    """
    Generate vector embeddings for document chunks and user queries.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def generate_embeddings(self, texts: list[str]):
        """
        Convert a list of texts into numerical vector embeddings.
        """

        if not texts:
            raise ValueError("Input texts cannot be empty.")

        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True
        )

        return embeddings

    def generate_query_embedding(self, query: str):
        """
        Generate an embedding for a single user query.
        """

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        return embedding
