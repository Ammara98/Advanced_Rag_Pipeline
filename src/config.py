import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1")

DATA_DIR = BASE_DIR / "data"
DOCS_PATH = Path(os.getenv("RAG_DOCS_PATH", DATA_DIR / "docs"))
FAISS_INDEX_PATH = Path(os.getenv("RAG_FAISS_INDEX_PATH", DATA_DIR / "faiss_index.bin"))
CACHE_DB_PATH = Path(os.getenv("RAG_DB_PATH", DATA_DIR / "rag_cache.db"))

EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")

DOC_CHUNK_SIZE = int(os.getenv("DOC_CHUNK_SIZE", "500"))
DOC_CHUNK_OVERLAP = int(os.getenv("DOC_CHUNK_OVERLAP", "100"))

TOP_K_LIGHT = int(os.getenv("TOP_K_LIGHT", "3"))
TOP_K_HEAVY = int(os.getenv("TOP_K_HEAVY", "8"))
