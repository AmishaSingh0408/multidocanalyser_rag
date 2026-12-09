import re
import time
import numpy as np


class SemanticCache:
    """Semantic cache with query normalization and intent validation."""

    ABBREVIATIONS = {
        "RAG": "Retrieval-Augmented Generation",
        "LLM": "Large Language Model",
        "FAISS": "Facebook AI Similarity Search",
        "NLP": "Natural Language Processing",
    }

    STOP_WORDS = {
        "what", "does", "do", "is", "are", "the", "a", "an",
        "how", "why", "when", "where", "which", "who",
        "explain", "describe", "tell", "me", "about",
        "stand", "for", "full", "form", "of", "and",
        "to", "in", "on", "with", "work", "works"
    }

    def __init__(
        self,
        similarity_threshold: float = 0.85,
        embedding_generator=None
    ):
        if not 0 <= similarity_threshold <= 1:
            raise ValueError("Similarity threshold must be between 0 and 1.")

        if embedding_generator is None:
            raise ValueError("An embedding generator must be provided.")

        self.similarity_threshold = similarity_threshold
        self.embedding_generator = embedding_generator

        self.cache = []
        self.hits = 0
        self.misses = 0

    @classmethod
    def normalize_query(cls, query: str) -> str:
        normalized = query

        for abbreviation, full_form in cls.ABBREVIATIONS.items():
            pattern = r"\b" + re.escape(abbreviation) + r"\b"
            normalized = re.sub(
                pattern,
                full_form,
                normalized,
                flags=re.IGNORECASE
            )

        return normalized

    @classmethod
    def get_intent(cls, query: str) -> str:
        query = query.lower()

        if re.search(
            r"\b(stand for|full form|abbreviation|expand)\b",
            query
        ):
            return "definition"

        if re.search(
            r"\b(how|process|workflow|steps)\b",
            query
        ):
            return "process"

        return "general"

    @classmethod
    def get_content_terms(cls, query: str) -> set:
        normalized = cls.normalize_query(query).lower()
        words = re.findall(r"[a-z0-9]+", normalized)

        return {
            word for word in words
            if word not in cls.STOP_WORDS and len(word) > 1
        }

    @classmethod
    def has_compatible_terms(cls, query_a: str, query_b: str) -> bool:
        terms_a = cls.get_content_terms(query_a)
        terms_b = cls.get_content_terms(query_b)

        if not terms_a or not terms_b:
            return False

        overlap = len(terms_a & terms_b) / len(terms_a | terms_b)

        return overlap >= 0.5

    def get(self, query: str):
        if not query.strip():
            raise ValueError("Query cannot be empty.")

        normalized_query = self.normalize_query(query)
        query_intent = self.get_intent(query)

        query_embedding = self.embedding_generator.generate_query_embedding(
            normalized_query
        )
        query_embedding = np.asarray(query_embedding).flatten()

        best_match = None
        best_similarity = -1.0

        for entry in self.cache:

            # Reject questions with different intentions.
            if entry["intent"] != query_intent:
                continue

            # Reject questions about different concepts.
            if not self.has_compatible_terms(
                normalized_query,
                entry["normalized_query"]
            ):
                continue

            similarity = float(
                np.dot(query_embedding, entry["embedding"])
            )

            if similarity > best_similarity:
                best_similarity = similarity
                best_match = entry

        if (
            best_match is not None
            and best_similarity >= self.similarity_threshold
        ):
            self.hits += 1

            return {
                "answer": best_match["answer"],
                "sources": best_match["sources"],
                "similarity": best_similarity,
                "original_query": best_match["query"]
            }

        self.misses += 1
        return None

    def set(self, query: str, answer: str, sources: list):
        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if not answer.strip():
            raise ValueError("Answer cannot be empty.")

        normalized_query = self.normalize_query(query)

        embedding = self.embedding_generator.generate_query_embedding(
            normalized_query
        )
        embedding = np.asarray(embedding).flatten()

        self.cache.append({
            "query": query,
            "normalized_query": normalized_query,
            "intent": self.get_intent(query),
            "embedding": embedding,
            "answer": answer,
            "sources": list(sources),
            "created_at": time.time()
        })

    def clear(self):
        self.cache.clear()
        self.hits = 0
        self.misses = 0

    def get_stats(self):
        total = self.hits + self.misses

        return {
            "cache_entries": len(self.cache),
            "hits": self.hits,
            "misses": self.misses,
            "total_requests": total,
            "hit_rate": self.hits / total if total else 0
        }