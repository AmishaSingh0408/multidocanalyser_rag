import pytest
from app.generation.llm_generator import LLMGenerator

def test_generate_answer(monkeypatch):
    def mock_generate(**kwargs):
        return {
            "response": "RAG retrieves relevant information. [Source: rag_intro.txt]"
        }

    monkeypatch.setattr("ollama.generate", mock_generate)

    generator = LLMGenerator()
    chunks = [{
        "doc_name": "rag_intro.txt",
        "text": "RAG retrieves relevant information from documents."
    }]

    answer = generator.generate_answer("What is RAG?", chunks)

    assert "RAG retrieves relevant information" in answer

def test_empty_query():
    generator = LLMGenerator()

    with pytest.raises(ValueError):
        generator.generate_answer("   ", [])

def test_no_retrieved_chunks():
    generator = LLMGenerator()

    answer = generator.generate_answer("What is RAG?", [])

    assert answer == "I don't know based on the provided documents."

def test_empty_chunk_content():
    generator = LLMGenerator()

    chunks = [{
        "doc_name": "empty.txt",
        "text": "   "
    }]

    answer = generator.generate_answer("What is RAG?", chunks)

    assert answer == "I don't know based on the provided documents."

def test_prompt_contains_context_and_query(monkeypatch):
    captured = {}

    def mock_generate(**kwargs):
        captured.update(kwargs)
        return {"response": "RAG uses retrieved context."}

    monkeypatch.setattr("ollama.generate", mock_generate)

    generator = LLMGenerator()
    chunks = [{
        "doc_name": "rag_intro.txt",
        "text": "RAG uses retrieved document context."
    }]

    generator.generate_answer("How does RAG work?", chunks)

    assert "RAG uses retrieved document context." in captured["prompt"]
    assert "How does RAG work?" in captured["prompt"]
    assert captured["model"] == "phi3:mini"