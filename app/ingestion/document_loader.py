
from pathlib import Path
import pymupdf


def extract_text_from_pdf(file_path: str) -> str:
    """Extract text from a PDF file."""

    text = ""

    with pymupdf.open(file_path) as pdf:
        for page in pdf:
            text += page.get_text() + "\n"

    return text.strip()


def extract_text_from_txt(file_path: str) -> str:
    """Read text from a TXT file."""

    return Path(file_path).read_text(encoding="utf-8")


def load_document(file_path: str) -> dict:
    """Load a PDF or TXT document and return its extracted content."""

    path = Path(file_path)
    extension = path.suffix.lower()

    if extension == ".pdf":
        content = extract_text_from_pdf(file_path)

    elif extension == ".txt":
        content = extract_text_from_txt(file_path)

    else:
        raise ValueError(f"Unsupported file format: {extension}")

    if not content.strip():
        raise ValueError(f"No text could be extracted from: {path.name}")

    return {
        "doc_name": path.name,
        "text": content
    }
