import time

from app.retrieval.retrieval_pipeline import RetrievalPipeline
from app.generation.llm_generator import LLMGenerator
from app.cache.semantic_cache import SemanticCache

class RAGPipeline:
    """Complete RAG pipeline with safe semantic caching."""

    def __init__(
        self,
        model_name: str = "phi3:mini",
        score_threshold: float = 0.30,
        cache_threshold: float = 0.85,
        enable_cache: bool = True
    ):
        self.retrieval_pipeline = RetrievalPipeline()
        self.llm_generator = LLMGenerator(model_name)

        self.score_threshold = score_threshold
        self.enable_cache = enable_cache

        self.semantic_cache = SemanticCache(
            similarity_threshold=cache_threshold,
            embedding_generator=self.retrieval_pipeline.embedding_generator
        )

    def build(
        self,
        directory: str,
        chunk_size: int = 50,
        overlap: int = 10
    ):
        document_count = self.retrieval_pipeline.build(
            directory,
            chunk_size=chunk_size,
            overlap=overlap
        )

        # Old cached answers must not survive a document rebuild.
        self.semantic_cache.clear()

        return document_count

    def ask(self, query: str, top_k: int = 3) -> dict:

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        start_time = time.perf_counter()

        # 1. Try a safe semantic cache match.
        if self.enable_cache:
            cached_result = self.semantic_cache.get(query)

            if cached_result is not None:
                return {
                    "query": query,
                    "answer": cached_result["answer"],
                    "sources": cached_result["sources"],
                    "retrieved_chunks": [],
                    "cache_hit": True,
                    "cache_similarity": cached_result["similarity"],
                    "latency_seconds": time.perf_counter() - start_time
                }

        # 2. Retrieve relevant document chunks.
        retrieved_chunks = self.retrieval_pipeline.retrieve(
            query,
            top_k=top_k,
            score_threshold=self.score_threshold
        )

        # 3. Generate a grounded answer.
        answer = self.llm_generator.generate_answer(
            query,
            retrieved_chunks
        )

        sources = list(dict.fromkeys(
            chunk["doc_name"] for chunk in retrieved_chunks
        ))

        # 4. Cache only answers supported by retrieved documents.
        # Never cache abstentions.
        if (
            self.enable_cache
            and retrieved_chunks
            and answer != self.llm_generator.ABSTENTION
        ):
            self.semantic_cache.set(
                query=query,
                answer=answer,
                sources=sources
            )

        return {
            "query": query,
            "answer": answer,
            "sources": sources,
            "retrieved_chunks": retrieved_chunks,
            "cache_hit": False,
            "cache_similarity": None,
            "latency_seconds": time.perf_counter() - start_time
        }