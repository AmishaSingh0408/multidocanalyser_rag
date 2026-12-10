# Multi-Document RAG Question Answering System

A modular **Retrieval-Augmented Generation (RAG)** application that answers questions using a collection of PDF and TXT documents. It combines sentence-aware document chunking, Sentence Transformers embeddings, FAISS similarity search, Phi-3 Mini through Ollama, and a semantic cache.

The system is designed to return document-grounded answers, identify their source documents, and abstain when the indexed documents do not contain relevant information.

## Architecture

The diagram below reflects the implementation in this repository, including the semantic-cache-first query path and the separate evaluation workflows.

```mermaid
flowchart TD
    subgraph INGESTION["1. Document ingestion and indexing"]
        A["PDF / TXT documents"] --> B["Document loader<br/>PyMuPDF / UTF-8 text"]
        B --> C["Sentence-aware chunker<br/>chunking + optional overlap"]
        C --> D["Document chunks + metadata"]
        D --> E["SentenceTransformer<br/>all-MiniLM-L6-v2"]
        E --> F["Normalized embeddings"]
        F --> G[("FAISS vector index")]
    end

    subgraph QUERY["2. Question answering"]
        Q["User question"] --> H["Semantic cache lookup"]
        H -->|"Cache hit"| R["Return cached answer + sources"]
        H -->|"Cache miss"| I["Query normalization + embedding"]
        I --> J["FAISS similarity search<br/>Top-K + score threshold"]
        G --> J
        J --> K["Retrieved chunks + source metadata"]
        K --> L["LLM generator"]
        L --> C{"Supported abbreviation<br/>pattern found in retrieved text?"}
        C -->|"Yes"| N["Direct extraction<br/>from document text"]
        C -->|"No"| M["Phi-3 Mini via Ollama"]
        M --> O["Generated answer or abstention"]
        N --> O
        O --> S{"Retrieved chunks and<br/>non-abstaining answer?"}
        S -->|"Yes"| T["Store answer in semantic cache"]
        S -->|"No"| U["Skip cache"]
        T --> P["Return answer + source documents"]
        U --> P
    end

    subgraph EVALUATION["3. Evaluation"]
        V["Retrieval evaluation"]
        W["Generation evaluation"]
        X["Semantic-cache evaluation"]
    end

    G -. "indexed corpus" .-> V
    O -. "generated responses" .-> W
    H -. "cache matching and latency" .-> X
```

### Query flow

1. The semantic cache checks whether a sufficiently similar question has already been answered.
2. A cache hit returns the stored answer and source metadata.
3. On a cache miss, the question is normalized and embedded.
4. FAISS retrieves the Top-K most similar document chunks; a similarity threshold filters weaker matches.
5. The generator uses the retrieved context. Supported abbreviation/full-form questions can be answered directly from the retrieved text; other questions are sent to Phi-3 Mini through Ollama.
6. If no relevant chunks are retrieved, the system returns: `I don't know based on the provided documents.`
7. Only answers generated with retrieved chunks and without abstention are added to the semantic cache. Rebuilding the document index clears the cache.

## Features

- **Multi-document ingestion:** reads PDF and TXT files from a directory.
- **PDF text extraction:** uses PyMuPDF.
- **Sentence-aware chunking:** groups sentences into chunks and supports configurable overlap.
- **Semantic embeddings:** uses the `sentence-transformers/all-MiniLM-L6-v2` model.
- **Vector search:** uses FAISS with normalized embeddings and inner-product similarity.
- **Retrieval controls:** configurable Top-K and similarity score threshold.
- **LLM answer generation:** uses Phi-3 Mini through Ollama.
- **Grounding and abstention:** supplies retrieved text as context and abstains when no relevant chunks are found.
- **Source metadata:** returns the document filenames associated with retrieved chunks.
- **Semantic caching:** uses normalized query embeddings, intent checks, content-term overlap, and a configurable similarity threshold.
- **Cache safety:** does not cache abstentions and clears cached answers when the document index is rebuilt.
- **Evaluation suite:** separate scripts for retrieval, generation, and semantic-cache evaluation.
- **Automated tests:** pytest test suite covering core components and pipeline behavior.

## Technology stack

| Area | Technology |
|---|---|
| Language | Python |
| PDF extraction | PyMuPDF |
| Text processing | NLTK and custom sentence-aware chunker |
| Embeddings | Sentence Transformers — `all-MiniLM-L6-v2` |
| Vector search | FAISS |
| LLM | Phi-3 Mini |
| Local model runtime | Ollama |
| Numerical operations | NumPy |
| Testing | pytest |

## Project structure

```text
multidocanalyser_rag/
├── app/
│   ├── ingestion/
│   │   ├── document_loader.py
│   │   ├── document_processor.py
│   │   └── text_chunker.py
│   ├── retrieval/
│   │   ├── embedding_generator.py
│   │   ├── vector_store.py
│   │   └── retrieval_pipeline.py
│   ├── generation/
│   │   ├── llm_generator.py
│   │   └── rag_pipeline.py
│   ├── cache/
│   │   └── semantic_cache.py
│   └── main.py
├── evaluation/
│   ├── evaluation_dataset.json
│   ├── evaluate_retrieval.py
│   ├── evaluate_generation.py
│   ├── evaluate_cache.py
│   └── generation_results.json
├── sample_docs/
│   ├── rag_intro.pdf
│   └── rag_intro.txt
├── tests/
├── debug_retrieval.py
├── debug_generation_context.py
├── requirements.txt
└── README.md
```

## Getting started

### 1. Prerequisites

- Python 3.10 or newer
- [Ollama](https://ollama.com/) installed and running
- Git

### 2. Clone the repository

```bash
git clone https://github.com/AmishaSingh0408/multidocanalyser_rag.git
cd multidocanalyser_rag
```

### 3. Create and activate a virtual environment

**Windows PowerShell**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python -m venv venv
source venv/bin/activate
```

### 4. Install Python dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Download the language model

Make sure Ollama is running, then execute:

```bash
ollama pull phi3:mini
```

The embedding model `all-MiniLM-L6-v2` is loaded through Sentence Transformers and may be downloaded on the first run. A previously cached model can be used when network access is unavailable.

### 6. Add documents

Place the PDF and/or TXT files you want to query inside the `sample_docs/` directory. The current command-line entry point builds its index from this directory.

### 7. Run the application

From the repository root:

```bash
python -m app.main
```

Ask questions about the indexed documents. Type `exit` or `quit` to stop.

## Evaluation

The repository includes a 40-question evaluation dataset: **33 answerable questions and 7 unanswerable questions**. Evaluation is split into three scripts so retrieval quality, generated answers, and cache behavior can be inspected separately.

Run each evaluation from the repository root:

```bash
python -m evaluation.evaluate_retrieval
python -m evaluation.evaluate_generation
python -m evaluation.evaluate_cache
```

### Recorded evaluation results

The following are measured results from the development runs. Runtime and latency can vary with hardware, model warm-up, and local environment.

#### Retrieval evaluation

Configuration: Top-K = 3, score threshold = 0.32, chunk size = 20, overlap = 0.

| Metric | Result |
|---|---:|
| Mean precision | 0.7879 |
| Mean recall | 1.0000 |
| Retrieval success rate on answerable questions | 100.00% |
| False retrieval rate on unanswerable questions | 0.00% |
| Index build time | 0.19 s |
| Evaluation time | 2.98 s |

#### Generation evaluation

The checked-in `evaluation/generation_results.json` contains the recorded 40-question run:

| Metric | Result |
|---|---:|
| Mean Token F1 across answerable questions | 0.4302 |
| Correct abstention accuracy | 100.00% (7/7) |
| Expected-source coverage | 100.00% |
| Filename-based citation coverage | 100.00% |
| False answers on unanswerable questions | 0 |

**How to interpret these metrics:**
- Token F1 measures lexical overlap between the expected and generated answers; it is not a direct measure of factual accuracy or semantic correctness.
- Expected-source coverage checks whether at least one expected source was retrieved for an answerable question. It does not verify every generated claim.
- Filename-based citation coverage checks whether a retrieved source filename appears in the generated answer. It does not validate claim-level citations.
- False answers counts unanswerable questions that received a non-abstaining answer; it does not measure factual errors on answerable questions.

#### Semantic-cache evaluation

Recorded controlled benchmark:

| Metric | Result |
|---|---:|
| Semantic paraphrase match success | 50.00% (1/2 tested pairs) |
| False-hit rate on unrelated questions | 0.00% (0/2 tested questions) |
| Average cache-hit latency | 0.0227 s |
| Average uncached latency | 3.0805 s |
| Measured latency savings | 99.26% |

The latency comparison used one benchmark question and three measured repetitions for each path after the cache was populated. These results are benchmark-specific, not a guarantee of the same savings for every query.

#### Automated tests

The latest local test run completed with **38 passed**:

```bash
pytest -q
```

## Configuration notes

- `RAGPipeline` defaults: model `phi3:mini`, retrieval score threshold `0.30`, semantic-cache threshold `0.85`.
- The command-line entry point in `app/main.py` builds the sample document index with chunk size `200` and overlap `50`.
- The retrieval and generation evaluation scripts use their own explicit evaluation configuration (chunk size `20`, overlap `0`, Top-K `3`, score threshold `0.32`).
- The cache evaluation script uses chunk size `50`, overlap `10`, and cache threshold `0.85`.

These settings are intentionally documented separately because application defaults and evaluation settings are not identical.

## Limitations

- The current application indexes files from the local `sample_docs/` directory; it is a command-line application, not a hosted upload interface.
- FAISS index and semantic-cache entries are held in memory for the running process; the current implementation does not persist them across restarts.
- Answer quality depends on retrieved context and the local Phi-3 Mini model. The evaluation results show that some answerable questions still receive incomplete or imprecise responses.
- Filename-based citation coverage is not claim-level citation verification.
- The included evaluation dataset is small and focused on the supplied sample documents; results should not be generalized to unrelated corpora.

## Future improvements

- Add persistent vector-index and cache storage.
- Add a user interface and document-management workflow.
- Improve answer evaluation with semantic and claim-level grounding metrics.
- Expand evaluation to larger, more diverse document collections.
- Explore hybrid retrieval and reranking.

## Author

**Amisha Singh**  
GitHub: [AmishaSingh0408](https://github.com/AmishaSingh0408)

---

If you find this project useful, feel free to ⭐ the repository.
