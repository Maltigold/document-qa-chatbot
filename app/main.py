"""REST API for the document Q&A bot.

    uvicorn app.main:app --reload
    curl -X POST localhost:8000/ask -H 'content-type: application/json' \
         -d '{"question": "Which forecasting model won?"}'
"""
from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from docqa.pipeline import DocQA  # noqa: E402

CORPUS = Path(os.getenv("DOCQA_CORPUS", Path(__file__).resolve().parents[1] / "corpus"))

app = FastAPI(title="Document Q&A chatbot", version="1.0.0")


@lru_cache(maxsize=1)
def get_qa() -> DocQA:
    return DocQA.from_folder(CORPUS)


class Question(BaseModel):
    question: str = Field(..., min_length=3, max_length=500, examples=["What ROC-AUC did the churn model get?"])
    use_llm: bool = Field(False, description="Use Claude to write the answer (needs ANTHROPIC_API_KEY)")


class SourceOut(BaseModel):
    doc: str
    title: str
    text: str
    score: float


class AnswerOut(BaseModel):
    question: str
    answer: str
    answered: bool
    coverage: float
    mode: str
    sources: list[SourceOut]
    cited: list[int]


@app.get("/health")
def health():
    qa = get_qa()
    return {"status": "ok", "documents": len({c.doc for c in qa.chunks}), "chunks": len(qa.chunks)}


@app.get("/documents")
def documents():
    qa = get_qa()
    docs: dict[str, int] = {}
    for c in qa.chunks:
        docs[c.doc] = docs.get(c.doc, 0) + 1
    return [{"doc": d, "chunks": n} for d, n in docs.items()]


@app.post("/ask", response_model=AnswerOut)
def ask(q: Question):
    a = get_qa().ask(q.question, use_llm=q.use_llm)
    return AnswerOut(question=a.question, answer=a.answer, answered=a.answered, coverage=a.coverage,
                     mode=a.mode, sources=[SourceOut(**s.__dict__) for s in a.sources], cited=a.cited)
