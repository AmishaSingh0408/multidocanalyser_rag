from app.retrieval.retrieval_pipeline import RetrievalPipeline

pipeline = RetrievalPipeline()

print("Building retrieval index with smaller chunks...")

pipeline.build(
    "sample_docs",
    chunk_size=20,
    overlap=10
)

queries = [
    "What happens after documents are divided into chunks?",
    "Where are embeddings stored?",
    "What does RAG stand for?",
    "How does RAG work?",
    "Which company created the FAISS library?"
]

for query in queries:
    print("\n" + "=" * 65)
    print("QUERY:", query)

    results = pipeline.retrieve(
        query,
        top_k=3,
        score_threshold=0.0
    )

    for result in results:
        print("-" * 50)
        print("Source:", result["doc_name"])
        print("Score:", round(result["score"], 4))
        print("Text:", result["text"])