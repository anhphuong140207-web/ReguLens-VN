"""Comparable BM25, dense, and reciprocal-rank-fusion retrieval."""
from __future__ import annotations

import re
from dataclasses import dataclass
from time import perf_counter
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

from .prepare import Chunk


def tokenize(text: str) -> list[str]:
    return re.findall(r"[\wÀ-ỹ]+", text.lower(), flags=re.UNICODE)


@dataclass
class RetrievalResult:
    method: str
    results: list[dict[str, Any]]
    latency_ms: float


class Retriever:
    def __init__(self, chunks: list[Chunk], dense_model: str | None = None):
        self.chunks = chunks
        self.bm25_index = BM25Okapi([tokenize(c.text) for c in chunks])
        self.encoder = None
        self.embeddings = None
        if dense_model:
            try:
                from sentence_transformers import SentenceTransformer
                self.encoder = SentenceTransformer(dense_model)
                self.embeddings = self.encoder.encode([c.text for c in chunks], normalize_embeddings=True)
            except Exception:
                self.encoder = None

    def _pack(self, order: list[int], scores: list[float], method: str, k: int, elapsed: float) -> RetrievalResult:
        items = []
        for idx in order[:k]:
            c = self.chunks[idx]
            items.append({"chunk_id": c.chunk_id, "title": c.title, "text": c.text, "score": float(scores[idx]), "source": c.source, "parent_id": c.parent_id})
        return RetrievalResult(method, items, elapsed * 1000)

    def bm25(self, query: str, k: int = 5) -> RetrievalResult:
        started = perf_counter()
        scores = np.asarray(self.bm25_index.get_scores(tokenize(query)), dtype=float)
        order = list(np.argsort(-scores))
        return self._pack(order, scores.tolist(), "bm25", k, perf_counter() - started)

    def dense(self, query: str, k: int = 5) -> RetrievalResult:
        started = perf_counter()
        if self.encoder is None or self.embeddings is None:
            return RetrievalResult("dense", [], (perf_counter() - started) * 1000)
        vector = self.encoder.encode([query], normalize_embeddings=True)[0]
        scores = np.asarray(self.embeddings @ vector, dtype=float)
        order = list(np.argsort(-scores))
        return self._pack(order, scores.tolist(), "dense", k, perf_counter() - started)

    def hybrid(self, query: str, k: int = 5) -> RetrievalResult:
        started = perf_counter()
        lexical = self.bm25(query, max(k, 10)).results
        dense = self.dense(query, max(k, 10)).results
        ranks: dict[str, float] = {}
        for rank, item in enumerate(lexical, 1):
            ranks[item["chunk_id"]] = ranks.get(item["chunk_id"], 0) + 1 / (60 + rank)
        for rank, item in enumerate(dense, 1):
            ranks[item["chunk_id"]] = ranks.get(item["chunk_id"], 0) + 1 / (60 + rank)
        by_id = {c.chunk_id: c for c in self.chunks}
        items = []
        for chunk_id, score in sorted(ranks.items(), key=lambda x: -x[1])[:k]:
            c = by_id[chunk_id]
            items.append({"chunk_id": c.chunk_id, "title": c.title, "text": c.text, "score": score, "source": c.source, "parent_id": c.parent_id})
        return RetrievalResult("hybrid", items, (perf_counter() - started) * 1000)
