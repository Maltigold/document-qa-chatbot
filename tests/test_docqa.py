import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from docqa.pipeline import NO_ANSWER, DocQA  # noqa: E402
from docqa.text import chunk_document, split_sentences, stem, tokenize  # noqa: E402


@pytest.fixture(scope="module")
def qa():
    return DocQA.from_folder(ROOT / "corpus")


def test_tokenize_drops_stopwords_and_stems():
    assert tokenize("What are the dashboards?") == ["dashboard"]
    assert stem("studies") == "study"


def test_chunks_keep_headings_and_respect_size():
    md = "# Doc\n\n## Section A\n" + "Word sentence here. " * 100 + "\n\n## Section B\nShort text here."
    chunks = chunk_document("doc", md, max_words=60)
    assert {c.title for c in chunks} == {"Doc › Section A", "Doc › Section B"}
    assert all(len(c.text.split()) <= 63 for c in chunks)


def test_sentence_split_handles_bullets():
    assert split_sentences("First point is here.\n- Second point is here") == ["First point is here.", "Second point is here"]


@pytest.mark.parametrize("retriever", ["bm25", "tfidf", "lsa", "hybrid"])
def test_every_retriever_finds_the_churn_doc(retriever):
    qa = DocQA.from_folder(ROOT / "corpus", retriever=retriever)
    top = qa.retrieve("ROC-AUC of the churn prediction model", k=3)
    assert any(c.doc == "customer-churn-prediction-api" for c, _ in top)


def test_answers_with_fact_and_sources(qa):
    a = qa.ask("What ROC-AUC did the churn model get on the test set?")
    assert a.answered and "0.844" in a.answer
    assert a.sources[0].doc == "customer-churn-prediction-api"


def test_refuses_when_documents_do_not_cover_it(qa):
    a = qa.ask("What is the capital of France?")
    assert not a.answered and a.answer == NO_ANSWER


def test_api():
    from app.main import app

    client = TestClient(app)
    assert client.get("/health").json()["status"] == "ok"
    r = client.post("/ask", json={"question": "Where did Temitope do his master's degree?"})
    assert r.status_code == 200 and "Manchester Metropolitan" in r.json()["answer"]
    assert client.post("/ask", json={"question": "?"}).status_code == 422
