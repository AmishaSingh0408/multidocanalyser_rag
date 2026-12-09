from app.generation.rag_pipeline import RAGPipeline


def main():
    print("=" * 60)
    print("       MULTI-DOCUMENT RAG QUESTION ANSWERING SYSTEM")
    print("=" * 60)

    print("\nInitializing RAG pipeline...")

    rag = RAGPipeline()

    print("\nLoading documents and building the retrieval index...")

    try:
        total_chunks = rag.build(
            directory="sample_docs",
            chunk_size=200,
            overlap=50
        )
    except Exception as error:
        print(f"\nError while building pipeline: {error}")
        return

    print(f"\nSuccessfully indexed {total_chunks} document chunks!")

    print("\nYou can now ask questions about your documents.")
    print("Type 'exit' to quit.")

    while True:
        query = input("\nYour question: ").strip()

        if query.lower() in ["exit", "quit"]:
            print("\nThank you for using the RAG system!")
            break

        if not query:
            print("Please enter a question.")
            continue

        try:
            result = rag.ask(query, top_k=3)

            print("\nAnswer:")
            print(result["answer"])

            print("\nCache Information:")
            print(f"Cache Status: {'HIT' if result['cache_hit'] else 'MISS'}")

            if result["cache_hit"]:
                print(f"Similarity Score: {result['cache_similarity']:.4f}")

            print(f"Response Latency: {result['latency_seconds']:.4f} seconds")

            print(f"Cache Hit Rate: {rag.semantic_cache.get_stats()['hit_rate']:.2%}")

            print("\nSource documents:")
            if result["sources"]:
                for source in result["sources"]:
                    print(f"- {source}")
            else:
                print("No sources found.")

        except Exception as error:
            print(f"\nError generating answer: {error}")


if __name__ == "__main__":
    main()