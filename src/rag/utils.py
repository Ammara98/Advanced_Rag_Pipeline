from typing import List
from textwrap import wrap


def chunk_text(text: str, chunk_size: int, overlap: int) -> List[str]:
    words = text.split()
    chunks: List[str] = []
    start = 0
    while start < len(words):
        end = min(len(words), start + chunk_size)
        chunk = " ".join(words[start:end]).strip()
        if chunk:
            chunks.append(chunk)
        if end == len(words):
            break
        start = max(0, end - overlap)
    return chunks


def format_docs(docs: List[str]) -> str:
    joined = "\n\n".join(docs)
    lines = wrap(joined, width=120)
    return "\n".join(lines)
