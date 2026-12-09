from app.generation.rag_pipeline import RAGPipeline

pipeline = RAGPipeline(
    model_name="phi3:mini",
    score_threshold=0.32,
    enable_cache=False
)

pipeline.build("sample_docs", chunk_size=20, overlap=0)

questions = [
    "What is the first step in the RAG document processing workflow?",
    "What is the purpose of retrieving chunks?",
    "What are the three PDF processing steps described?",
    "Does the PDF document describe RAG?",
    "How are information retrieval and language models related in RAG?"
]

for question in questions:
    print("\n" + "=" * 70)
    print(f"QUESTION: {question}")
    print("=" * 70)

    chunks = pipeline.retrieval_pipeline.retrieve(
        question,
        top_k=3,
        score_threshold=0.32
    )

    if not chunks:
        print("No relevant chunks retrieved.")
        continue

    for index, chunk in enumerate(chunks, start=1):
        print(f"\nChunk {index}")
        print(f"Source: {chunk['doc_name']}")
        print(f"Score: {chunk.get('score', 'N/A')}")
        print(f"Content: {chunk['text']}")