# Document Q&A Chatbot

A chatbot that answers questions from a set of documents and **shows exactly where each answer came from**. It uses retrieval-augmented question answering: find the passages that match the question, then answer only from those passages. If the documents don't cover the question, it says so instead of guessing.

**[Try the live demo](https://maltigold.github.io/document-qa-chatbot/)**: it's loaded with my own project write-ups and CV, and you can drop in your own PDF, text or markdown files. Everything runs in your browser, so files never leave your device.

![CI](https://github.com/Maltigold/document-qa-chatbot/actions/workflows/ci.yml/badge.svg)

![Demo screenshot](docs/screenshot.png)

## Why I built it

Most "chat with your documents" tools send everything to a large language model and trust what comes back. For business documents such as policies, reports and contracts, two things matter more than fluent wording: **the answer must be traceable to a source**, and **the bot must admit when it doesn't know**. This project focuses on those two parts, retrieval and refusal, and measures how well each one works.

## How it works

1. **Split.** Each document is cut into passages along its headings. Long sections are packed into passages of about 120 words made of whole sentences and bullet points, overlapping by one sentence, so a fact is never cut in half. Each passage keeps its heading, and the heading is indexed too.
2. **Retrieve.** The question is matched against every passage. I compared four retrievers:
   * **BM25**, the classic keyword ranking used by search engines;
   * **TF-IDF** cosine similarity;
   * **LSA**, dense "semantic" vectors from a truncated SVD of the TF-IDF matrix, which can match related words;
   * **Hybrid**, which combines BM25 and LSA rankings with reciprocal rank fusion.

   All four use light stemming ("dashboards" matches "dashboard") and a small synonym list ("master's" also matches "MSc", "salary" also matches "pay").
3. **Answer or decline.** The bot measures how much of the question (weighted by how rare each word is) appears in the top passages. Below 50% it replies "I couldn't find that in the documents". Otherwise it quotes the best-matching sentences, in reading order, and cites the passages it quoted.
4. **Optional LLM.** With `ANTHROPIC_API_KEY` set and `use_llm=True`, the same retrieved passages are sent to Claude with an instruction to answer only from them and cite them. The default extractive mode needs no API key and cannot invent facts, because every word of the answer is copied from a document.

## Results

I wrote two question sets about the documents, each with the fact the answer must contain:

* a **development set** (36 answerable and 8 unanswerable questions), used while building and to choose the 50% threshold;
* a **held-out test set** (20 answerable and 5 unanswerable questions), written before the final tuning and never used to choose any setting.

Held-out test set:

| Retriever | Passage with the answer ranked 1st (Hit@1) | In the top 3 (Hit@3) | MRR | Answer contains the right fact | Unanswerable questions correctly declined |
|---|---|---|---|---|---|
| BM25 | **75%** | 100% | **0.86** | 80% | 3 of 5 |
| TF-IDF | 55% | 100% | 0.74 | 85% | 4 of 5 |
| LSA (dense) | 55% | 95% | 0.74 | 85% | 4 of 5 |
| **Hybrid (BM25 + LSA)** | 65% | 100% | 0.82 | **90%** | **4 of 5** |

Only 1 of the 20 answerable test questions was wrongly declined (5%), with every retriever.

![Retrieval comparison](reports/figures/retrieval_comparison.png)

What I learned:

* **Classic keyword search is hard to beat on small, focused documents.** BM25 put the right passage first most often. The hybrid retriever ranked slightly lower on Hit@1 but produced more correct answers, because its top three passages were more varied, which gives the answer step more good sentences to choose from.
* **Ranking the right passage isn't the hard part. Choosing the sentence is.** The answer passage was in the top 3 for every test question, but only 80–90% of answers contained the fact, depending on the retriever. In one test failure the bot found the right section but quoted the dataset description instead of the attrition rate.
* **"I don't know" needs its own tuning.** The threshold chart below shows the trade-off on the development set: below 0.45 the bot starts answering questions it shouldn't, and above 0.55 it starts declining questions it could answer. 0.5 sits in the middle of the safe range.
* **Off-topic questions that reuse the documents' vocabulary are the hardest to decline.** The one unanswerable test question the hybrid bot answered was "Which football team does he support?": "team" and "support" both appear in the documents, in a different sense.

![Refusal threshold](reports/figures/refusal_threshold.png)

**Limits.** I wrote both the documents and the questions, and the test set is small (25 questions), so treat these as rough figures, not a benchmark. Real embedding models (for example sentence-transformers) would likely handle paraphrases better than LSA. They weren't used here because the build environment couldn't download model weights. The `Retriever` interface makes them easy to add.

## Browser demo

[`docs/docqa.js`](docs/docqa.js) is a JavaScript port of the Python engine using the BM25 retriever, so the demo needs no server. A **parity test** ([`tests/test_parity.py`](tests/test_parity.py)) runs both versions on every evaluation question and checks that the passages, coverage scores, answers and citations are identical. PDFs are read in the browser with pdf.js.

## Run it yourself

```bash
pip install -r requirements.txt

# Chat in the terminal with the built-in documents, or any folder of .md / .txt / .pdf files
PYTHONPATH=src python -m docqa.cli corpus
PYTHONPATH=src python -m docqa.cli path/to/your/documents --retriever bm25

# REST API
PYTHONPATH=src uvicorn app.main:app --reload
curl -X POST localhost:8000/ask -H 'content-type: application/json' \
     -d '{"question": "Which forecasting model had the lowest error?"}'

# Docker, with your own documents
docker build -t docqa .
docker run -p 8000:8000 -v "$PWD/my-docs:/app/corpus" docqa

# Tests, evaluation and the web index
pytest -q
python eval/run_eval.py
python scripts/build_web_index.py
```

In Python:

```python
from docqa.pipeline import DocQA

qa = DocQA.from_folder("corpus", retriever="hybrid")
answer = qa.ask("What ROC-AUC did the churn model get on the test set?")
print(answer.answer)                                   # quoted sentences
print([answer.sources[i].title for i in answer.cited])  # where they came from
```

API endpoints: `POST /ask` (question, optional `use_llm`), `GET /documents` and `GET /health`. Input is validated, so an empty question returns a 422 error.

## Project structure

```
corpus/                 the documents (my project write-ups, experience and skills)
src/docqa/
  text.py               tokenising, stemming, synonyms, section-aware chunking
  retrievers.py         BM25, TF-IDF, LSA and hybrid retrievers
  pipeline.py           DocQA: retrieve, decide whether to answer, extract, cite, optional LLM
  cli.py                terminal chat
app/main.py             FastAPI service
eval/                   development and held-out question sets, evaluation script
results/                metrics as CSV
reports/figures/        charts
docs/                   browser demo (GitHub Pages): index.html, docqa.js, corpus.json
tests/                  unit, API and Python–JavaScript parity tests
```

## Tools

Python, scikit-learn (TF-IDF, truncated SVD), NumPy, FastAPI, Pydantic, pypdf, Docker, pytest, GitHub Actions, JavaScript, pdf.js, Matplotlib
