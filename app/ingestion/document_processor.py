
from pathlib import Path

from app.ingestion.document_loader import load_document
from app.ingestion.text_chunker import chunk_text


def process_documents(
    directory: str,
    chunk_size: int = 200,
    overlap: int = 50
) -> list:
    """
    Load PDF/TXT documents from a directory,
    extract text, and split it into chunks.
    """

    directory_path = Path(directory)

    if not directory_path.exists():
        raise FileNotFoundError(f"Directory not found: {directory}")

    if not directory_path.is_dir():
        raise NotADirectoryError(f"Not a directory: {directory}")

    processed_chunks = []

    supported_files = sorted(
        file for file in directory_path.iterdir()
        if file.is_file() and file.suffix.lower() in [".pdf", ".txt"]
    )

    for file_path in supported_files:
        document = load_document(str(file_path))

        chunks = chunk_text(
            document["text"],
            chunk_size=chunk_size,
            overlap=overlap
        )

        for chunk_id, chunk in enumerate(chunks):
            processed_chunks.append({
                "doc_name": document["doc_name"],
                "chunk_id": chunk_id,
                "text": chunk
            })

    return processed_chunks
