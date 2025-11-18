import json
from pathlib import Path
from typing import List

import faiss
import numpy as np

from src.config import DOCS_PATH, FAISS_INDEX_PATH, DOC_CHUNK_SIZE, DOC_CHUNK_OVERLAP
from src.models.embedding_client import embed_texts
from src.rag.utils import chunk_text


def load_documents(path: Path) -> List[str]:
    docs: List[str] = []
    for file in sorted(path.glob("*.txt")):
        text = file.read_text(encoding="utf-8")
        docs.append(text)
    return docs


def build_index(docs: List[str]) -> None:
    chunks: List[str] = []
    for doc in docs:
        chunks.extend(chunk_text(doc, DOC_CHUNK_SIZE, DOC_CHUNK_OVERLAP))

    if not chunks:
        raise RuntimeError("No text chunks found. Put .txt files under data/docs.")

    embeddings = embed_texts(chunks)
    dim = embeddings.shape[1]

    index = faiss.IndexFlatL2(dim)
    index.add(embeddings.astype("float32"))

    FAISS_INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(FAISS_INDEX_PATH))

    meta = {
        "chunks": chunks,
        "dim": dim,
    }
    meta_path = FAISS_INDEX_PATH.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Index written to {FAISS_INDEX_PATH}")


def _load_meta() -> dict:
    meta_path = FAISS_INDEX_PATH.with_suffix(".meta.json")
    if not meta_path.exists():
        raise RuntimeError("Metadata file missing. Rebuild index.")
    return json.loads(meta_path.read_text(encoding="utf-8"))


def load_index():
    if not FAISS_INDEX_PATH.exists():
        raise RuntimeError("FAISS index not found. Run this module to build it.")
    index = faiss.read_index(str(FAISS_INDEX_PATH))
    meta = _load_meta()
    chunks: List[str] = meta["chunks"]
    return index, chunks


def retrieve(query: str, k: int) -> List[str]:
    index, chunks = load_index()
    from src.models.embedding_client import embed_text  # lazy import

    q_vec = embed_text(query).astype("float32")[None, :]
    distances, indices = index.search(q_vec, k)
    idxs = indices[0]
    results: List[str] = []
    for i in idxs:
        if i < 0 or i >= len(chunks):
            continue
        results.append(chunks[i])
    return results


if __name__ == "__main__":
    DOCS_PATH.mkdir(parents=True, exist_ok=True)
    docs = load_documents(DOCS_PATH)
    if not docs:
        raise SystemExit(f"No docs in {DOCS_PATH}. Add .txt files then re-run.")
    build_index(docs)
