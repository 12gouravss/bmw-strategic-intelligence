import json
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from api import llm, retriever

DATA = Path(os.getenv("DATA_DIR", "data"))
SECTIONS = {
    "opportunities", "risks", "trends", "competitors",
    "recommendations", "ceo_briefing", "sentiment",
}

app = FastAPI(title="BMW Strategic Intelligence API", version="1.0.0")


def _results():
    return json.loads((DATA / "analysis_results.json").read_text())


@app.get("/")
def root():
    return {
        "service": "BMW Strategic Intelligence API",
        "endpoints": ["/health", "/analysis", "/analysis/{section}", "/ask"],
        "sections": sorted(SECTIONS),
    }


@app.get("/health")
def health():
    return {"status": "ok", "llm_backend": os.getenv("LLM_BACKEND", "mock")}


@app.get("/analysis")
def analysis():
    return _results()


@app.get("/analysis/{section}")
def analysis_section(section: str):
    if section not in SECTIONS:
        raise HTTPException(404, f"unknown section '{section}'")
    return _results()[section]


class AskRequest(BaseModel):
    question: str
    top_k: int = 5


@app.post("/ask")
def ask(body: AskRequest):
    hits = retriever.search(body.question, top_k=body.top_k)
    context = retriever.format_context(hits)
    text = llm.answer(body.question, context)
    return {
        "question": body.question,
        "answer": text,
        "sources": [{"title": h["title"], "url": h["url"]} for h in hits],
        "backend": os.getenv("LLM_BACKEND", "mock"),
    }
