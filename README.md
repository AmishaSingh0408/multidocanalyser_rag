#  RAG From Scratch — Multi-Document Semantic Search Pipeline

This project implements a **Retrieval-Augmented Generation (RAG) pipeline from scratch** using Python, FAISS, and Sentence Transformers.
It allows users to upload multiple documents (PDF or TXT) and perform **semantic search queries** to retrieve the most relevant text chunks.

---

##  Features

*  Upload multiple PDFs or text documents
*  Automatic text chunking with overlap
*  SentenceTransformer embeddings
*  FAISS vector similarity search
*  Semantic query retrieval
*  Minimal preprocessing pipeline
*  Works directly in Google Colab / Local Python

---

##  How It Works

### 1️ Document Loading

* Extracts text from PDFs using PyMuPDF
* Supports `.pdf` and `.txt` files

### 2️ Text Chunking

* Splits documents into manageable chunks
* Uses overlap for better context retention

### 3️ Embedding Generation

* Uses `all-MiniLM-L6-v2` SentenceTransformer model
* Converts text chunks into vector embeddings

### 4️ Vector Indexing

* FAISS index built for fast similarity search

### 5️ Semantic Retrieval

* User query converted into embedding
* Top relevant chunk returned with similarity score

---

##  Tech Stack

* Python
* Sentence Transformers
* FAISS (Facebook AI Similarity Search)
* NLTK
* NumPy
* PyMuPDF

---

##  Installation

Install dependencies:

```bash
pip install sentence-transformers faiss-cpu nltk numpy pymupdf
```

---

##  How to Run

### Option 1 — Google Colab

1. Open notebook in Colab
2. Upload PDF/TXT documents
3. Run all cells
4. Enter queries interactively

---

### Option 2 — Local System

```bash
python rag_from_scratch.py
```

Upload documents when prompted and start querying.

---

##  Project Structure

```
project/
│
├── rag_from_scratch.py
├── README.md
└── sample_docs/
```

---

##  Example Use Cases

* Document Q&A systems
* Research paper search
* Knowledge base assistants
* Multi-document semantic search
* AI chatbot context retrieval

---

##  Future Improvements

* Add LLM answer generation layer
* Streamlit / Web UI
* Hybrid search (BM25 + Vector)
* Database storage
* Chunk metadata filtering

---

##  Contributing

Pull requests are welcome!
Feel free to open issues for suggestions.

---

##  Author

**Amisha Singh**
AI/ML Engineer | Data Science Enthusiast
GitHub: https://github.com/AmishaSingh0408

---

##  If you like this project

Give it a star ⭐ on GitHub!
