"""Retrieval-augmented question answering over a folder of documents.

    from docqa.pipeline import DocQA
    qa = DocQA.from_folder("corpus")
    qa.ask("What ROC-AUC did the churn model get?")

By default answers are *extractive*: the bot quotes the best-matching sentences
from the documents and cites where they came from, so it cannot invent facts.
If ANTHROPIC_API_KEY is set (and use_llm=True), the same retrieved passages are
sent to Claude, which writes a fluent answer restricted to those passages.
"""
from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from .retrievers import BM25, RETRIEVERS
from .text import Chunk, chunk_document, query_groups, split_sentences, tokenize

NO_ANSWER = "I couldn't find that in the documents. Try rephrasing, or ask about something they cover."


def read_document(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        return "\n".join(p.extract_text() or "" for p in PdfReader(str(path)).pages)
    return path.read_text(encoding="utf-8", errors="ignore")


@dataclass
class Source:
    doc: str
    title: str
    text: str
    score: float


@dataclass
class Answer:
    question: str
    answer: str
    answered: bool
    coverage: float
    sources: list[Source] = field(default_factory=list)
    mode: str = "extractive"
    cited: list[int] = field(default_factory=list)  # indexes of the sources the answer quotes


class DocQA:
    def __init__(self, chunks: list[Chunk], retriever: str = "hybrid", min_coverage: float = 0.5, top_k: int = 4):
        if not chunks:
            raise ValueError("No text found in the documents")
        self.chunks = chunks
        self.retriever = RETRIEVERS[retriever](chunks)
        self.bm25 = self.retriever if isinstance(self.retriever, BM25) else BM25(chunks)
        self.min_coverage = min_coverage
        self.top_k = top_k

    @classmethod
    def from_folder(cls, folder: str | Path, **kw) -> "DocQA":
        chunks: list[Chunk] = []
        for p in sorted(Path(folder).iterdir()):
            if p.suffix.lower() in {".md", ".txt", ".pdf"}:
                chunks += chunk_document(p.stem, read_document(p))
        return cls(chunks, **kw)

    # -- retrieval ---------------------------------------------------------
    def retrieve(self, question: str, k: int | None = None) -> list[tuple[Chunk, float]]:
        return [(self.chunks[i], s) for i, s in self.retriever.search(question, k or self.top_k)]

    def _idf(self, token: str) -> float:
        # Words never seen in the documents get the highest possible weight,
        # so a question about something absent scores low coverage.
        return self.bm25.idf.get(token, math.log(1 + len(self.chunks) / 0.5))

    def coverage(self, question: str, chunk: Chunk) -> float:
        """Share of the question's (IDF-weighted) meaning words found in a chunk."""
        return self.coverage_tokens(question, set(chunk.tokens))

    def coverage_tokens(self, question: str, tokens: set[str]) -> float:
        return self._group_overlap(question, tokens) / max(self._group_total(question), 1e-9)

    def _group_weights(self, question: str):
        for original, g in query_groups(question):
            yield original, g, self._idf(original)

    def _group_total(self, question: str) -> float:
        return sum(w for _, _, w in self._group_weights(question))

    def _group_overlap(self, question: str, tokens: set[str]) -> float:
        total = 0.0
        for original, g, w in self._group_weights(question):
            if original in tokens:
                total += w
            elif g & tokens:
                total += 0.7 * w
        return total

    # -- answering ---------------------------------------------------------
    def ask(self, question: str, use_llm: bool = False) -> Answer:
        hits = self.retrieve(question)
        sources = [Source(c.doc, c.title, c.text, round(s, 4)) for c, s in hits]
        # Coverage is measured over the top passages together, so a question
        # whose words are spread over two neighbouring passages still counts.
        cov = self.coverage_tokens(question, {t for c, _ in hits[:3] for t in c.tokens}) if hits else 0.0
        if not hits or cov < self.min_coverage:
            return Answer(question, NO_ANSWER, False, round(cov, 3), sources)
        if use_llm and os.getenv("ANTHROPIC_API_KEY"):
            return Answer(question, self._llm_answer(question, hits), True, round(cov, 3), sources, "llm",
                          list(range(len(sources))))
        text, cited = self._extractive(question, hits)
        return Answer(question, text, text != NO_ANSWER, round(cov, 3), sources, cited=cited)

    _NUMERIC_Q = re.compile(r"\b(how (many|much|accurate|long|fast)|percent|percentage|rate|auc|accuracy|cost|forecast|speed|share|number)\b", re.I)
    _TECHNICAL = re.compile(r"[\w-]+/[\w./-]+|\.(csv|pbix|py|json)\b|=|DAX measures|Visuals:", re.ASCII)

    def _sentence_score(self, question: str, sentence: str, title_tokens: set[str], wants_number: bool) -> float:
        # A sentence is read together with its section heading: under the heading
        # "British Airways via Forage", "Built a Random Forest model" answers a
        # question about the Forage simulation even without repeating the name.
        own = set(tokenize(sentence))
        s = self._group_overlap(question, own | title_tokens) + 0.2 * self._group_overlap(question, own)
        if wants_number and re.search(r"\d", sentence):
            s *= 1.3  # "how many / what rate" questions want a figure
        if self._TECHNICAL.search(sentence):
            s = 0.0  # file paths and formulas are never used as an answer
        return s

    def _extractive(self, question: str, hits, n_sentences: int = 3) -> tuple[str, list[int]]:
        """Pick the sentences / bullet points that best answer the question,
        mostly from the top passage, and return them in reading order. A very
        short pick (often a label or list heading) brings the next line with it."""
        wants_number = bool(self._NUMERIC_Q.search(question))
        scored, seen = [], set()
        sentences_by_chunk = []
        for rank, (chunk, _) in enumerate(hits[:3]):
            sents = split_sentences(chunk.text)
            sentences_by_chunk.append(sents)
            title_tokens = set(tokenize(chunk.title.split(" › ")[-1]))
            for pos, sent in enumerate(sents):
                key = sent.lower()
                if key in seen or sent.endswith("?"):
                    continue
                seen.add(key)
                s = self._sentence_score(question, sent, title_tokens, wants_number)
                scored.append((s / (1 + 0.4 * rank), rank, pos, sent))
        if not scored:
            return NO_ANSWER, []
        top = max(x[0] for x in scored)
        if top <= 0:
            return NO_ANSWER, []
        best = sorted((x for x in scored if x[0] >= 0.6 * top), key=lambda x: -x[0])[:n_sentences]
        picked = {(r, p) for _, r, p, _ in best}
        for _, r, p, sent in list(best):
            nxt = (r, p + 1)
            if len(sent.split()) < 10 and p + 1 < len(sentences_by_chunk[r]) and nxt not in picked:
                picked.add(nxt)
        out = [sentences_by_chunk[r][p] for r, p in sorted(picked)]
        return " ".join(x.rstrip(".") + "." for x in out), sorted({r for r, _ in picked})

    def _llm_answer(self, question: str, hits) -> str:
        import httpx

        context = "\n\n".join(f"[{i + 1}] ({c.doc} › {c.title})\n{c.text}" for i, (c, _) in enumerate(hits))
        prompt = (
            "Answer the question using ONLY the numbered sources below. Cite sources like [1]. "
            "If the sources don't contain the answer, say you couldn't find it.\n\n"
            f"Sources:\n{context}\n\nQuestion: {question}"
        )
        r = httpx.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": os.environ["ANTHROPIC_API_KEY"],
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": os.getenv("DOCQA_MODEL", "claude-haiku-5-5"),
                "max_tokens": 400,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=30,
        )
        r.raise_for_status()
        return "".join(b.get("text", "") for b in r.json()["content"])
