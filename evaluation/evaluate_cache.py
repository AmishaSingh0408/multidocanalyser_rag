
import statistics

from app.generation.rag_pipeline import RAGPipeline


DOCUMENTS_PATH = "sample_docs"
CHUNK_SIZE = 50
CHUNK_OVERLAP = 10
CACHE_THRESHOLD = 0.85

SEMANTIC_PAIRS = [
    (
        "What does RAG stand for?",
        "What is the full form of RAG?"
    ),
    (
        "What does an embedding represent?",
        "What is the numerical representation of a text chunk?"
    ),
]

UNRELATED_QUESTIONS = [
    "Who founded ISRO?",
    "What is the capital of France?",
]

BENCHMARK_QUESTIONS = [
    "What does RAG stand for?",
]


def build_pipeline(enable_cache=True):
    pipeline = RAGPipeline(
        cache_threshold=CACHE_THRESHOLD,
        enable_cache=enable_cache
    )

    pipeline.build(
        DOCUMENTS_PATH,
        chunk_size=CHUNK_SIZE,
        overlap=CHUNK_OVERLAP
    )

    return pipeline


def warm_up():
    """Warm up Phi-3 without contaminating the evaluation cache."""
    print("\nWarming up the language model...")

    warmup_pipeline = build_pipeline(enable_cache=False)
    warmup_pipeline.ask("What does RAG stand for?")

    print("Warm-up complete.")


def evaluate_cache():
    print("=" * 60)
    print("             SEMANTIC CACHE EVALUATION")
    print("=" * 60)

    warm_up()

    cached_pipeline = build_pipeline(enable_cache=True)
    uncached_pipeline = build_pipeline(enable_cache=False)

    semantic_hits = 0
    false_hits = 0

    # --------------------------------------------------
    # 1. Semantic matching
    # --------------------------------------------------
    print("\n1. SEMANTIC MATCHING TESTS")

    semantic_hit_latencies = []

    for original, paraphrase in SEMANTIC_PAIRS:
        first = cached_pipeline.ask(original)

        print(f"\nOriginal: {original}")
        print(f"Original status: {'HIT' if first['cache_hit'] else 'MISS'}")

        second = cached_pipeline.ask(paraphrase)

        print(f"Paraphrase: {paraphrase}")
        print(f"Paraphrase status: {'HIT' if second['cache_hit'] else 'MISS'}")

        if second["cache_hit"]:
            semantic_hits += 1
            semantic_hit_latencies.append(second["latency_seconds"])
            print(f"Similarity: {second['cache_similarity']:.4f}")

    # --------------------------------------------------
    # 2. False-hit testing
    # --------------------------------------------------
    print("\n2. UNRELATED QUESTION TESTS")

    for question in UNRELATED_QUESTIONS:
        result = cached_pipeline.ask(question)

        print(f"\nQuestion: {question}")
        print(f"Cache status: {'HIT' if result['cache_hit'] else 'MISS'}")

        if result["cache_hit"]:
            false_hits += 1

    # --------------------------------------------------
    # 3. Controlled latency comparison
    # --------------------------------------------------
    print("\n3. CACHED VS UNCACHED LATENCY")

    cached_pipeline.semantic_cache.clear()

    cached_latencies = []
    uncached_latencies = []

    repetitions = 3

    for question in BENCHMARK_QUESTIONS:
        print(f"\nQuestion: {question}")

        # Generate the answer once to populate the cache.
        initial = cached_pipeline.ask(question)

        if initial["cache_hit"]:
            raise RuntimeError("Expected an initial cache MISS.")

        # Measure only cache HIT requests.
        for _ in range(repetitions):
            result = cached_pipeline.ask(question)

            if not result["cache_hit"]:
                raise RuntimeError("Expected a cache HIT.")

            cached_latencies.append(result["latency_seconds"])

        # Measure equivalent uncached requests.
        for _ in range(repetitions):
            result = uncached_pipeline.ask(question)
            uncached_latencies.append(result["latency_seconds"])

    # --------------------------------------------------
    # 4. Calculate metrics
    # --------------------------------------------------
    stats = cached_pipeline.semantic_cache.get_stats()

    semantic_success_rate = (
        semantic_hits / len(SEMANTIC_PAIRS)
        if SEMANTIC_PAIRS else 0
    )

    false_hit_rate = (
        false_hits / len(UNRELATED_QUESTIONS)
        if UNRELATED_QUESTIONS else 0
    )

    avg_cached = statistics.mean(cached_latencies)
    avg_uncached = statistics.mean(uncached_latencies)

    latency_savings = (
        (avg_uncached - avg_cached) / avg_uncached * 100
        if avg_uncached else 0
    )

    # --------------------------------------------------
    # 5. Final report
    # --------------------------------------------------
    print("\n" + "=" * 60)
    print("                 EVALUATION RESULTS")
    print("=" * 60)

    print(f"Cache hits: {stats['hits']}")
    print(f"Cache misses: {stats['misses']}")
    print(f"Overall cache hit rate: {stats['hit_rate']:.2%}")

    print(f"\nSemantic pairs tested: {len(SEMANTIC_PAIRS)}")
    print(f"Successful semantic matches: {semantic_hits}")
    print(f"Semantic match success rate: {semantic_success_rate:.2%}")

    print(f"\nUnrelated questions tested: {len(UNRELATED_QUESTIONS)}")
    print(f"False hits: {false_hits}")
    print(f"False-hit rate: {false_hit_rate:.2%}")

    print(f"\nLatency repetitions per question: {repetitions}")
    print(f"Average cache HIT latency: {avg_cached:.4f} seconds")
    print(f"Average uncached latency: {avg_uncached:.4f} seconds")
    print(f"Latency savings: {latency_savings:.2f}%")

    print("=" * 60)


if __name__ == "__main__":
    evaluate_cache()
