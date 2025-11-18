from dataclasses import dataclass
from typing import List, Literal, Dict, Any

from langgraph.graph import StateGraph, END

from src.config import TOP_K_LIGHT, TOP_K_HEAVY
from src.models.llm_client import LlamaClient
from src.rag.caching import RagCache
from src.rag.index import retrieve
from src.rag.utils import format_docs


RagMode = Literal["light", "heavy"]


@dataclass
class RagState:
    query: str
    mode: RagMode = "light"
    retrieved_docs: List[str] | None = None
    answer: str | None = None
    critique: str | None = None
    needs_revision: bool | None = None
    metadata: Dict[str, Any] | None = None


llm = LlamaClient()
cache = RagCache()


def route_mode(state: RagState) -> RagState:
    q = state.query.lower()
    if any(x in q for x in ["compare", "difference", "pros and cons", "trade-off"]):
        state.mode = "heavy"
    elif len(q.split()) > 18:
        state.mode = "heavy"
    else:
        state.mode = "light"
    return state


def retrieve_docs(state: RagState) -> RagState:
    k = TOP_K_HEAVY if state.mode == "heavy" else TOP_K_LIGHT
    state.retrieved_docs = retrieve(state.query, k=k)
    return state


def generate_answer(state: RagState) -> RagState:
    docs_text = format_docs(state.retrieved_docs or [])
    system_prompt = (
        "You answer questions using only the context provided. "
        "If the answer is not in the context, say you are not sure."
    )
    user_prompt = f"Question: {state.query}\n\nContext:\n{docs_text}"
    answer = llm.simple_qa(system_prompt, user_prompt, temperature=0.1, max_tokens=512)
    state.answer = answer.strip()
    return state


def self_critique(state: RagState) -> RagState:
    docs_text = format_docs(state.retrieved_docs or [])
    system_prompt = (
        "You are reviewing an answer produced by another assistant. "
        "Check if it is grounded in the context and mark if it needs revision."
    )
    user_prompt = (
        f"Question: {state.query}\n\n"
        f"Context:\n{docs_text}\n\n"
        f"Answer:\n{state.answer}\n\n"
        "Return a short critique and finish with a line `NEEDS_REVISION: yes` or `NEEDS_REVISION: no`."
    )
    critique = llm.simple_qa(system_prompt, user_prompt, temperature=0.1, max_tokens=256)
    state.critique = critique.strip()
    marker = "NEEDS_REVISION:"
    line = next((l for l in critique.splitlines() if marker in l), "")
    needs_revision = "yes" in line.lower()
    state.needs_revision = needs_revision
    return state


def corrective_step(state: RagState) -> RagState:
    if not state.needs_revision:
        return state

    k_extra = TOP_K_HEAVY
    extra_docs = retrieve(state.query, k=k_extra)
    merged_docs = list(dict.fromkeys((state.retrieved_docs or []) + extra_docs))
    state.retrieved_docs = merged_docs

    docs_text = format_docs(merged_docs)
    system_prompt = (
        "You are revising a previous answer using more context. "
        "Use only the context. If you are still not sure, say so."
    )
    user_prompt = (
        f"Question: {state.query}\n\n"
        f"Previous answer:\n{state.answer}\n\n"
        f"New context:\n{docs_text}"
    )
    revised = llm.simple_qa(system_prompt, user_prompt, temperature=0.1, max_tokens=512)
    state.answer = revised.strip()
    return state


def write_cache(state: RagState) -> RagState:
    if not state.answer:
        return state
    cache.set(state.query, state.answer, state.mode)
    return state


def maybe_from_cache(query: str) -> str | None:
    return cache.get(query)


def build_graph():
    g = StateGraph(RagState)

    g.add_node("route_mode", route_mode)
    g.add_node("retrieve_docs", retrieve_docs)
    g.add_node("generate_answer", generate_answer)
    g.add_node("self_critique", self_critique)
    g.add_node("corrective_step", corrective_step)
    g.add_node("write_cache", write_cache)

    g.set_entry_point("route_mode")
    g.add_edge("route_mode", "retrieve_docs")
    g.add_edge("retrieve_docs", "generate_answer")
    g.add_edge("generate_answer", "self_critique")
    g.add_edge("self_critique", "corrective_step")
    g.add_edge("corrective_step", "write_cache")
    g.add_edge("write_cache", END)

    return g.compile()


graph = build_graph()


def run_rag(query: str) -> dict:
    cached = maybe_from_cache(query)
    if cached:
        return {"answer": cached, "cached": True}

    state = RagState(query=query)
    final_state: RagState = graph.invoke(state)  # type: ignore[arg-type]

    return {
        "answer": final_state.answer,
        "mode": final_state.mode,
        "cached": False,
        "critique": final_state.critique,
        "needs_revision": final_state.needs_revision,
    }
