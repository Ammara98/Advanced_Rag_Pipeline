from typing import List, Dict, Any
from dataclasses import dataclass

from src.rag.pipeline import run_rag


@dataclass
class EvalExample:
    query: str
    expected_keywords: List[str]


def evaluate_dataset(examples: List[EvalExample]) -> Dict[str, Any]:
    rows = []
    hits = 0
    for ex in examples:
        out = run_rag(ex.query)
        answer = (out.get("answer") or "").lower()
        found = [kw for kw in ex.expected_keywords if kw.lower() in answer]
        ok = len(found) == len(ex.expected_keywords)
        if ok:
            hits += 1
        rows.append(
            {
                "query": ex.query,
                "answer_preview": answer[:200],
                "expected": ex.expected_keywords,
                "found": found,
                "ok": ok,
            }
        )
    acc = hits / max(1, len(examples))
    return {"accuracy": acc, "rows": rows}
