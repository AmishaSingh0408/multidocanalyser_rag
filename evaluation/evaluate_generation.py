
import json
import re
import time
from pathlib import Path
from collections import Counter

from app.generation.rag_pipeline import RAGPipeline


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "evaluation" / "evaluation_dataset.json"
DOCUMENTS_PATH = PROJECT_ROOT / "sample_docs"


def normalize_text(text):
    """Normalize text for token-level comparison."""
    text = text.lower()
    return re.findall(r"\b\w+\b", text)


def calculate_token_f1(expected, generated):
    """Calculate token-level precision, recall and F1."""
    expected_tokens = normalize_text(expected)
    generated_tokens = normalize_text(generated)

    if not expected_tokens or not generated_tokens:
        return 0.0

    expected_counts = Counter(expected_tokens)
    generated_counts = Counter(generated_tokens)

    common = sum(
        (expected_counts & generated_counts).values()
    )

    precision = common / len(generated_tokens)
    recall = common / len(expected_tokens)

    if precision + recall == 0:
        return 0.0

    return 2 * precision * recall / (precision + recall)


def evaluate_generation():
    print("=" * 60)
    print("          LLM GENERATION EVALUATION")
    print("=" * 60)

    # 1. Load evaluation dataset
    print("\n[1/5] Loading evaluation dataset...")

    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    questions = dataset["questions"]
    print(f"Loaded {len(questions)} questions.")

    # 2. Initialize RAG pipeline
    print("\n[2/5] Initializing RAG pipeline...")

    pipeline = RAGPipeline(
        model_name="phi3:mini",
        score_threshold=0.32,
        enable_cache=False
    )

    # 3. Build retrieval index
    print("\n[3/5] Building retrieval index...")

    pipeline.build(
        str(DOCUMENTS_PATH),
        chunk_size=20,
        overlap=0
    )

    print("Retrieval index built successfully.")

    # 4. Evaluate answers
    print("\n[4/5] Evaluating generated answers...\n")

    answerable_scores = []
    correct_abstentions = 0
    false_answers = 0
    source_matches = 0
    citation_matches = 0

    total_answerable = sum(
        item["answerable"] for item in questions
    )

    total_unanswerable = len(questions) - total_answerable

    results = []
    evaluation_start = time.perf_counter()

    for index, item in enumerate(questions, start=1):

        question = item["question"]
        expected = item.get("expected_answer", "")
        answerable = item["answerable"]
        expected_sources = set(item.get("relevant_sources", []))

        print(f"[{index}/{len(questions)}] {question}")

        try:
            result = pipeline.ask(question)

            answer = result["answer"]
            actual_sources = set(result["sources"])

            is_abstention = (
                answer.strip()
                == pipeline.llm_generator.ABSTENTION
            )

            if answerable:
                if is_abstention:
                    score = 0.0
                else:
                    score = calculate_token_f1(expected, answer)

                answerable_scores.append(score)

                if actual_sources & expected_sources:
                    source_matches += 1

                # Check whether the answer mentions a retrieved source.
                cited = any(
                    source.lower() in answer.lower()
                    for source in actual_sources
                )

                if cited:
                    citation_matches += 1

                print(f"  Expected: {expected}")
                print(f"  Generated: {answer}")
                print(f"  Token F1: {score:.4f}")

            else:
                if is_abstention:
                    correct_abstentions += 1
                    print("  Status: CORRECT ABSTENTION")
                else:
                    false_answers += 1
                    print("  Status: FALSE ANSWER")
                    print(f"  Generated: {answer}")

            results.append({
                "id": item["id"],
                "question": question,
                "expected_answer": expected,
                "generated_answer": answer,
                "answerable": answerable,
                "actual_sources": sorted(actual_sources),
                "expected_sources": sorted(expected_sources),
                "token_f1": (
                    score if answerable else None
                ),
                "cache_hit": result["cache_hit"],
                "latency_seconds": result["latency_seconds"]
            })

        except Exception as error:
            print(f"  ERROR: {error}")

    evaluation_time = time.perf_counter() - evaluation_start

    # 5. Calculate final metrics
    print("\n[5/5] Calculating evaluation metrics...")

    mean_f1 = (
        sum(answerable_scores) / len(answerable_scores)
        if answerable_scores else 0.0
    )

    abstention_accuracy = (
        correct_abstentions / total_unanswerable
        if total_unanswerable else 0.0
    )

    source_accuracy = (
        source_matches / total_answerable
        if total_answerable else 0.0
    )

    citation_coverage = (
        citation_matches / total_answerable
        if total_answerable else 0.0
    )

    print("\n" + "=" * 60)
    print("          GENERATION EVALUATION RESULTS")
    print("=" * 60)

    print(f"Total questions: {len(questions)}")
    print(f"Answerable questions: {total_answerable}")
    print(f"Unanswerable questions: {total_unanswerable}")

    print("\nGeneration Metrics:")
    print(f"Mean Token F1: {mean_f1:.4f}")
    print(
        f"Correct Abstention Accuracy: "
        f"{abstention_accuracy * 100:.2f}%"
    )
    print(
        f"Source Accuracy: "
        f"{source_accuracy * 100:.2f}%"
    )
    print(
        f"Citation Coverage: "
        f"{citation_coverage * 100:.2f}%"
    )
    print(f"False Answers: {false_answers}")

    print("\nExecution Time:")
    print(f"Evaluation time: {evaluation_time:.2f} seconds")

    output_path = (
        PROJECT_ROOT / "evaluation" / "generation_results.json"
    )

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4, ensure_ascii=False)

    print(f"\nDetailed results saved to: {output_path}")
    print("=" * 60)


if __name__ == "__main__":
    evaluate_generation()
