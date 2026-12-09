import re
import ollama

class LLMGenerator:
    """Generate concise, document-grounded answers using Ollama."""

    ABSTENTION = "I don't know based on the provided documents."

    def __init__(self, model_name: str = "phi3:mini"):
        self.model_name = model_name

    def extract_abbreviation_answer(
        self,
        query: str,
        retrieved_chunks: list[dict]
    ):
        """
        Extract an abbreviation's full form directly from the documents.
        Avoid unnecessary LLM generation for simple definition questions.
        """

        asks_full_form = re.search(
            r"\b(stand for|full form|abbreviation|expand)\b",
            query,
            flags=re.IGNORECASE
        )

        if not asks_full_form:
            return None

        abbreviations = re.findall(r"\b[A-Z][A-Z0-9]{1,7}\b", query)

        for abbreviation in abbreviations:
            escaped = re.escape(abbreviation)

            patterns = [
                rf"([A-Za-z][A-Za-z-]*(?:\s+[A-Za-z][A-Za-z-]*){{1,8}})"
                rf"\s*\(\s*{escaped}\s*\)",

                rf"{escaped}\s*\(\s*"
                rf"([A-Za-z][A-Za-z-]*(?:\s+[A-Za-z][A-Za-z-]*){{1,8}})"
                rf"\s*\)"
            ]

            for chunk in retrieved_chunks:
                content = chunk.get("text", "")
                source = chunk.get("doc_name", "Unknown source")

                for pattern in patterns:
                    match = re.search(
                        pattern,
                        content,
                        flags=re.IGNORECASE
                    )

                    if match:
                        full_form = match.group(1).strip()

                        return (
                            f"{abbreviation} stands for {full_form}. "
                            f"(Source: {source})"
                        )

        return None

    def generate_answer(
        self,
        query: str,
        retrieved_chunks: list[dict]
    ) -> str:

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if not retrieved_chunks:
            return self.ABSTENTION

        # Handle simple acronym definitions directly from document text.
        extracted_answer = self.extract_abbreviation_answer(
            query,
            retrieved_chunks
        )

        if extracted_answer:
            return extracted_answer

        context_parts = []

        for chunk in retrieved_chunks:
            source = chunk.get("doc_name", "Unknown source")
            content = chunk.get("text", "")

            if content.strip():
                context_parts.append(
                    f"Source: {source}\nContent: {content}"
                )

        if not context_parts:
            return self.ABSTENTION

        context = "\n\n".join(context_parts)

        prompt = f"""
You are a document-grounded question-answering assistant.

Your task is to answer the QUESTION using only the supplied CONTEXT.

FOLLOW THIS ANSWERING PROCESS:

STEP 1 — UNDERSTAND THE QUESTION
Identify the exact information requested:
- A definition
- A specific processing step
- A sequence of steps
- A purpose or explanation
- A yes/no confirmation

STEP 2 — FIND THE EVIDENCE
- Read all supplied chunks carefully.
- Prefer the highest-ranked chunk when it directly answers the question.
- Use lower-ranked chunks only when they provide necessary supporting information.
- Do not confuse the general RAG workflow with the PDF-specific workflow.
- Do not treat an example as the requested category.

STEP 3 — FORM THE ANSWER
- Answer only what the question asks.
- Use the terminology from the context.
- For questions asking for steps, preserve their original order.
- For questions asking for a relationship, combine the relevant statements accurately.
- Keep the answer concise.
- Do not add assumptions, outside knowledge, or unsupported explanations.
- Never contradict the evidence.

STEP 4 — SOURCE
End every answer with the exact source filename:
(Source: filename)

If multiple documents directly support the answer, include their filenames.

If the context does not contain enough evidence to answer, respond exactly:
I don't know based on the provided documents.

CONTEXT:
{context}

QUESTION:
{query}

ANSWER:
"""

        response = ollama.generate(
            model=self.model_name,
            prompt=prompt,
            options={
                "temperature": 0,
                "num_predict": 180
            }
        )

        answer = response["response"].strip()

        if not answer:
            return self.ABSTENTION

        return answer