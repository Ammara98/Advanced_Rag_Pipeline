# Advanced RAG Pipeline (Local LLaMA + LangGraph)

This repo contains an advanced Retrieval-Augmented Generation (RAG) pipeline using:

- Local LLaMA via [Ollama](https://ollama.com/)
- `sentence-transformers` for embeddings
- FAISS as the vector index
- LangGraph to orchestrate a graph-based RAG workflow

Features:
- Basic chunking + embedding of local documents
- FAISS-based retrieval
- Simple caching layer backed by SQLite
- "Self-RAG" style answer + self-review
- A small "corrective" step that can re-run retrieval if the answer isn't grounded well
- A primitive adaptive router to switch between light and heavy retrieval

The goal is to keep things understandable and hackable, not to reproduce a full research implementation.

## Structure

```text
advanced-rag-pipeline/
  README.md
  requirements.txt
  data/
    docs/
      intro.txt
      architecture.txt
  src/
    config.py
    models/
      llm_client.py
      embedding_client.py
    rag/
      index.py
      caching.py
      pipeline.py
      evaluation.py
      utils.py
    app/
      api.py
```

## Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com/) installed and running locally
- A LLaMA model pulled into Ollama, for example:

```bash
ollama pull llama3.1
```

You can swap the model name via `OLLAMA_MODEL` env var.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Then build the index with the sample docs:

```bash
python -m src.rag.index
```

## Running the API

```bash
uvicorn src.app.api:app --reload
```

Then send queries:

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "How does this RAG pipeline work?"}'
```

## Env vars

- `OLLAMA_BASE_URL` (default: `http://localhost:11434`)
- `OLLAMA_MODEL` (default: `llama3.1`)
- `RAG_DB_PATH` (default: `./data/rag_cache.db`)
- `RAG_FAISS_INDEX_PATH` (default: `./data/faiss_index.bin`)
- `RAG_DOCS_PATH` (default: `./data/docs`)
