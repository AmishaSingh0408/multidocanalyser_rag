from app.ingestion.document_loader import load_document


def test_load_txt_document():
    result = load_document("sample_docs/rag_intro.txt")

    assert result["doc_name"] == "rag_intro.txt"
    assert "Retrieval-Augmented Generation" in result["text"]
    assert len(result["text"]) > 0


def test_load_pdf_document():
    result = load_document("sample_docs/rag_intro.pdf")

    assert result["doc_name"] == "rag_intro.pdf"
    assert "RAG processes PDF documents" in result["text"]
    assert len(result["text"]) > 0