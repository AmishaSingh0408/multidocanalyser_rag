import re

from app.ingestion.document_processor import process_documents
from app.retrieval.embedding_generator import EmbeddingGenerator
from app.retrieval.vector_store import VectorStore


class RetrievalPipeline:
    """
    Document processing -> Embeddings -> FAISS -> Search.
    """

    ABBREVIATIONS = {
        "RAG": "Retrieval-Augmented Generation",
        "LLM": "Large Language Model",
        "FAISS": "Facebook AI Similarity Search",
        "NLP": "Natural Language Processing",
    }

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.embedding_generator = EmbeddingGenerator(model_name)
        self.vector_store = VectorStore()
        self.documents = []

    @classmethod
    def normalize_query(cls, query: str) -> str:
        normalized = query

        for abbreviation, full_form in cls.ABBREVIATIONS.items():
            normalized = re.sub(
                r"\b" + re.escape(abbreviation) + r"\b",
                full_form,
                normalized,
                flags=re.IGNORECASE
            )

        return normalized

    def build(
        self,
        directory: str,
        chunk_size: int = 50,
        overlap: int = 10
    ):
        self.documents = process_documents(
            directory,
            chunk_size=chunk_size,
            overlap=overlap
        )

        if not self.documents:
            raise ValueError("No supported PDF or TXT documents found.")

        texts = [document["text"] for document in self.documents]
        embeddings = self.embedding_generator.generate_embeddings(texts)

        self.vector_store.build_index(embeddings, self.documents)

        return len(self.documents)

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        score_threshold: float = 0.30
    ) -> list[dict]:

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if not 0 <= score_threshold <= 1:
            raise ValueError("Score threshold must be between 0 and 1.")

        if not self.documents:
            raise ValueError("Retrieval pipeline has not been built.")

        normalized_query = self.normalize_query(query)

        query_embedding = self.embedding_generator.generate_query_embedding(
            normalized_query
        )

        retrieved_chunks = self.vector_store.search(
            query_embedding,
            top_k=top_k
        )

        relevant_chunks = [
            chunk for chunk in retrieved_chunks
            if chunk["score"] >= score_threshold
        ]

        return relevant_chunks