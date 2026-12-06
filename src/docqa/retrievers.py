"""Four retrievers that all share one interface: search(query, k) -> [(chunk_index, score)].

* BM25     - classic keyword ranking (what search engines used for decades)
* TF-IDF   - cosine similarity of TF-IDF vectors
* LSA      - "semantic" dense vectors from truncated SVD of the TF-IDF matrix,
             which can match related words that never appear together
* Hybrid   - reciprocal rank fusion of BM25 and LSA
"""
from __future__ import annotations

import math
from collections import Counter

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .text import Chunk, query_groups

SYN_WEIGHT = 0.7  # a synonym match counts 70% as much as the exact word


def expand(query: str) -> list[str]:
    return [t for _, g in query_groups(query) for t in sorted(g)]


class BM25:
    name = "BM25"

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tfs = [Counter(c.tokens) for c in chunks]
        self.lens = np.array([len(c.tokens) for c in chunks], dtype=float)
        self.avgdl = float(self.lens.mean()) if len(chunks) else 0.0
        df = Counter(t for tf in self.tfs for t in tf)
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def scores(self, query: str) -> np.ndarray:
        groups = query_groups(query)
        out = np.zeros(len(self.tfs))
        for i, tf in enumerate(self.tfs):
            norm = self.k1 * (1 - self.b + self.b * self.lens[i] / self.avgdl)
            for original, group in groups:
                best = 0.0
                for t in sorted(group):
                    f = tf.get(t)
                    if f:
                        w = 1.0 if t == original else SYN_WEIGHT
                        best = max(best, w * self.idf[t] * f * (self.k1 + 1) / (f + norm))
                out[i] += best
        return out

    def search(self, query: str, k: int = 5):
        s = self.scores(query)
        order = np.argsort(-s, kind="stable")[:k]
        return [(int(i), float(s[i])) for i in order if s[i] > 0]


class TfidfRetriever:
    name = "TF-IDF"

    def __init__(self, chunks: list[Chunk]):
        self.vec = TfidfVectorizer(analyzer=lambda x: x, sublinear_tf=True)
        self.matrix = self.vec.fit_transform([c.tokens for c in chunks])

    def search(self, query: str, k: int = 5):
        q = self.vec.transform([expand(query)])
        s = (self.matrix @ q.T).toarray().ravel()
        order = np.argsort(-s, kind="stable")[:k]
        return [(int(i), float(s[i])) for i in order if s[i] > 0]


class LSARetriever:
    name = "LSA (dense)"

    def __init__(self, chunks: list[Chunk], dims: int = 64, seed: int = 42):
        self.vec = TfidfVectorizer(analyzer=lambda x: x, sublinear_tf=True)
        tfidf = self.vec.fit_transform([c.tokens for c in chunks])
        dims = min(dims, tfidf.shape[0] - 1, tfidf.shape[1] - 1)
        self.svd = TruncatedSVD(n_components=dims, random_state=seed)
        self.emb = normalize(self.svd.fit_transform(tfidf))

    def search(self, query: str, k: int = 5):
        q = normalize(self.svd.transform(self.vec.transform([expand(query)])))
        s = self.emb @ q.ravel()
        order = np.argsort(-s, kind="stable")[:k]
        return [(int(i), float(s[i])) for i in order if s[i] > 0]


class HybridRetriever:
    """Reciprocal rank fusion: score = sum over retrievers of 1 / (60 + rank)."""

    name = "Hybrid (BM25 + LSA)"

    def __init__(self, chunks: list[Chunk], rrf_k: int = 60):
        self.parts = [BM25(chunks), LSARetriever(chunks)]
        self.rrf_k = rrf_k
        self.n = len(chunks)

    def search(self, query: str, k: int = 5):
        fused: dict[int, float] = {}
        for r in self.parts:
            for rank, (i, _) in enumerate(r.search(query, k=min(30, self.n))):
                fused[i] = fused.get(i, 0.0) + 1.0 / (self.rrf_k + rank + 1)
        return sorted(fused.items(), key=lambda x: -x[1])[:k]


RETRIEVERS = {"bm25": BM25, "tfidf": TfidfRetriever, "lsa": LSARetriever, "hybrid": HybridRetriever}
