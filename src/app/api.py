from fastapi import FastAPI
from pydantic import BaseModel

from src.rag.pipeline import run_rag

app = FastAPI(title="Advanced RAG Pipeline")


class QueryRequest(BaseModel):
    query: str


class QueryResponse(BaseModel):
    answer: str | None
    mode: str | None = None
    cached: bool | None = None
    needs_revision: bool | None = None
    critique: str | None = None


@app.post("/query", response_model=QueryResponse)
def query_rag(body: QueryRequest):
    result = run_rag(body.query)
    return QueryResponse(**result)
