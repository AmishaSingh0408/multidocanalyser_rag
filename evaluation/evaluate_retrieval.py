import json
import time
from pathlib import Path

from app.retrieval.retrieval_pipeline import RetrievalPipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "evaluation" / "evaluation_dataset.json"
DOCUMENTS_PATH = PROJECT_ROOT / "sample_docs"

def load_dataset():
    print("[1/4] Loading evaluation dataset...", flush=True)

    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    questions = dataset["questions"]
    print(f"Loaded {len(questions)} questions.", flush=True)

    return questions

def evaluate_retrieval(top_k=3, score_threshold=0.32):
    start_time = time.perf_counter()

    questions = load_dataset()

    print("\n[2/4] Initializing embedding model...", flush=True)
    pipeline = RetrievalPipeline()
    print("Embedding model initialized.", flush=True)

    print("\n[3/4] Building retrieval index...", flush=True)
    build_start = time.perf_counter()

    total_chunks = pipeline.build(
    str(DOCUMENTS_PATH),
    chunk_size=20,
    overlap=0
    )

    build_time = time.perf_counter() - build_start

    print(f"Indexed {total_chunks} chunks.", flush=True)
    print(f"Index building time: {build_time:.2f} seconds.", flush=True)

    print(f"\n[4/4] Evaluating {len(questions)} questions...\n", flush=True)

    total_precision = 0
    total_recall = 0
    answerable_count = 0
    unanswerable_count = 0
    successful_retrievals = 0
    false_retrievals = 0

    for index, item in enumerate(questions, start=1):
        question = item["question"]
        expected_sources = set(item["relevant_sources"])

        print(
            f"Processing question {index}/{len(questions)}: {question}",
            flush=True
        )

        retrieved_chunks = pipeline.retrieve(
            question,
            top_k=top_k,
            score_threshold=score_threshold
        )

        retrieved_sources = {
            chunk["doc_name"] for chunk in retrieved_chunks
        }

        if item["answerable"]:
            answerable_count += 1
            correct_sources = expected_sources & retrieved_sources

            precision = (
                len(correct_sources) / len(retrieved_sources)
                if retrieved_sources else 0
            )

            recall = (
                len(correct_sources) / len(expected_sources)
                if expected_sources else 0
            )

            total_precision += precision
            total_recall += recall

            if correct_sources:
                successful_retrievals += 1
                status = "SUCCESS"
            else:
                status = "MISS"

        else:
            unanswerable_count += 1

            if retrieved_chunks:
                false_retrievals += 1
                status = "FALSE RETRIEVAL"
            else:
                status = "CORRECT ABSTENTION"

        print(f"  Status: {status}", flush=True)
        print(f"  Expected: {sorted(expected_sources)}", flush=True)
        print(f"  Retrieved: {sorted(retrieved_sources)}\n", flush=True)

    mean_precision = total_precision / answerable_count if answerable_count else 0
    mean_recall = total_recall / answerable_count if answerable_count else 0

    success_rate = (
        successful_retrievals / answerable_count
        if answerable_count else 0
    )

    false_retrieval_rate = (
        false_retrievals / unanswerable_count
        if unanswerable_count else 0
    )

    total_time = time.perf_counter() - start_time

    print("\n" + "=" * 55)
    print("             RETRIEVAL EVALUATION RESULTS")
    print("=" * 55)

    print(f"Total questions: {len(questions)}")
    print(f"Answerable questions: {answerable_count}")
    print(f"Unanswerable questions: {unanswerable_count}")

    print("\nRetrieval Metrics:")
    print(f"Mean Precision: {mean_precision:.4f}")
    print(f"Mean Recall: {mean_recall:.4f}")
    print(f"Retrieval Success Rate: {success_rate:.2%}")
    print(f"False Retrieval Rate: {false_retrieval_rate:.2%}")

    print("\nExecution Time:")
    print(f"Index building: {build_time:.2f} seconds")
    print(f"Total evaluation: {total_time:.2f} seconds")

    print("\nConfiguration:")
    print(f"Top K: {top_k}")
    print(f"Similarity Threshold: {score_threshold}")

    print("=" * 55)

if __name__ == "__main__":
    evaluate_retrieval()