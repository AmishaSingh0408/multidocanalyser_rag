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
You are a precise question-answering assistant.

Answer the user's exact question using ONLY the supplied context.

STRICT RULES:
1. First identify exactly what the question is asking.
2. Give a direct answer in the first sentence.
3. If asked for a definition or full form, provide only that definition first.
4. If asked how something works, explain its process in clear steps.
5. Do not answer a different question.
6. Do not repeat the entire context.
7. Use the smallest amount of context necessary to answer the question.
8. If one retrieved chunk directly answers the question, base your answer on that chunk.
9. Use information from other chunks only when necessary to answer the question.
10. Do not add facts that are absent from the context.
11. Use no outside knowledge.
12. Cite the document name used.
13. If the context does not contain the answer, respond exactly:
I don't know based on the provided documents.

CONTEXT:
{context}

QUESTION:
{query}

Write a concise answer:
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