"""Comparable BM25, dense, and reciprocal-rank-fusion retrieval."""

from __future__ import annotations

import os
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from time import perf_counter
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

from .prepare import Chunk


def normalize_text(text: str) -> str:
    """Use one NFC/case-normalization path for corpus and query text."""
    return unicodedata.normalize("NFC", str(text)).casefold()


def tokenize(text: str) -> list[str]:
    # Keep Unicode words, article numbers, clause numbers, and numeric limits.
    # No query/chunk truncation or stop-word removal is applied.
    return re.findall(r"\w+", normalize_text(text), flags=re.UNICODE)


@lru_cache(maxsize=4096)
def _tokenize_cached(text: str) -> tuple[str, ...]:
    return tuple(tokenize(text))


@dataclass
class RetrievalResult:
    method: str
    results: list[dict[str, Any]]
    latency_ms: float


class Retriever:
    def __init__(
        self,
        chunks: list[Chunk],
        dense_model: str | None = None,
        *,
        dense_device: str = "auto",
        dense_batch_size: int = 32,
    ):
        self.chunks = self._deduplicate_chunks(chunks)
        self.bm25_index = BM25Okapi([list(_tokenize_cached(c.text)) for c in self.chunks])
        self.encoder = None
        self.embeddings = None
        self._dense_query_cache: dict[str, np.ndarray] = {}
        self._dense_query_cache_limit = max(0, int(os.getenv("REGULENS_DENSE_QUERY_CACHE_SIZE", "128")))
        self._bm25_query_cache: dict[str, np.ndarray] = {}
        self._bm25_query_cache_limit = max(0, int(os.getenv("REGULENS_BM25_QUERY_CACHE_SIZE", "256")))
        self.dense_error: str | None = None
        if dense_model:
            try:
                from sentence_transformers import SentenceTransformer

                self.encoder = SentenceTransformer(dense_model, device=self._resolve_device(dense_device))
                self.embeddings = np.asarray(
                    self.encoder.encode(
                        [normalize_text(c.text) for c in self.chunks],
                        batch_size=dense_batch_size,
                        normalize_embeddings=True,
                        convert_to_numpy=True,
                        show_progress_bar=False,
                    ),
                    dtype=np.float32,
                )
                # encode(normalize_embeddings=True) already returns unit vectors;
                # avoid allocating a second norms/division array for large corpora.
            except Exception as exc:
                self.encoder = None
                self.dense_error = f"{type(exc).__name__}: {exc}"

    @staticmethod
    def _resolve_device(requested: str) -> str:
        """Resolve auto without assuming CUDA exists on the deployment host."""
        if requested and requested != "auto":
            return requested
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
            if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
                return "mps"
        except Exception:
            pass
        return "cpu"

    @staticmethod
    def _deduplicate_chunks(chunks: list[Chunk]) -> list[Chunk]:
        """Idempotent index input: exact duplicate IDs are inserted once."""
        unique: list[Chunk] = []
        by_id: dict[str, Chunk] = {}
        for chunk in chunks:
            previous = by_id.get(chunk.chunk_id)
            if previous is None:
                by_id[chunk.chunk_id] = chunk
                unique.append(chunk)
                continue
            if previous.text == chunk.text and previous.document_id == chunk.document_id:
                continue
            raise ValueError(f"Conflicting duplicate chunk_id in retrieval index: {chunk.chunk_id}")
        return unique

    @staticmethod
    def _top_indices(scores: np.ndarray, k: int, *, positive_only: bool = False) -> list[int]:
        if k <= 0 or scores.size == 0:
            return []
        candidates = np.flatnonzero(scores > 0) if positive_only else np.arange(scores.size)
        if candidates.size == 0:
            return []
        limit = min(k, candidates.size)
        if limit < candidates.size:
            selected = np.argpartition(-scores[candidates], limit - 1)[:limit]
            candidates = candidates[selected]
        return [int(i) for i in candidates[np.argsort(-scores[candidates], kind="stable")]]

    def _pack(
        self, order: list[int], scores: Sequence[float] | np.ndarray, method: str, k: int, elapsed: float
    ) -> RetrievalResult:
        items = []
        seen_provisions: set[str] = set()
        for idx in order:
            c = self.chunks[idx]
            provision_id = str(c.source.get("provision_id") or c.chunk_id)
            if provision_id in seen_provisions:
                continue
            seen_provisions.add(provision_id)
            items.append(
                {
                    "chunk_id": c.chunk_id,
                    "provision_id": provision_id,
                    "title": c.title,
                    "text": c.text,
                    "score": float(scores[idx]),
                    "source": c.source,
                    "parent_id": c.parent_id,
                    "related_ids": c.related_ids or [],
                }
            )
            if len(items) >= k:
                break
        return RetrievalResult(method, items, elapsed * 1000)

    def bm25(self, query: str, k: int = 5) -> RetrievalResult:
        started = perf_counter()
        normalized_query = normalize_text(query)
        scores = self._bm25_query_cache.get(normalized_query)
        if scores is None:
            scores = np.asarray(self.bm25_index.get_scores(_tokenize_cached(normalized_query)), dtype=float)
            if self._bm25_query_cache_limit:
                if len(self._bm25_query_cache) >= self._bm25_query_cache_limit:
                    self._bm25_query_cache.pop(next(iter(self._bm25_query_cache)))
                self._bm25_query_cache[normalized_query] = scores
        order = self._top_indices(scores, k, positive_only=True)
        return self._pack(order, scores, "bm25", k, perf_counter() - started)

    def dense(self, query: str, k: int = 5) -> RetrievalResult:
        started = perf_counter()
        if self.encoder is None or self.embeddings is None:
            return RetrievalResult("dense", [], (perf_counter() - started) * 1000)
        normalized_query = normalize_text(query)
        vector = self._dense_query_cache.get(normalized_query)
        if vector is None:
            vector = np.asarray(
                self.encoder.encode(
                    [normalized_query], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
                )[0],
                dtype=np.float32,
            )
            norm = float(np.linalg.norm(vector))
            if norm > 0:
                vector = vector / norm
            if self._dense_query_cache_limit and len(self._dense_query_cache) >= self._dense_query_cache_limit:
                self._dense_query_cache.pop(next(iter(self._dense_query_cache)))
            if self._dense_query_cache_limit:
                self._dense_query_cache[normalized_query] = vector
        scores = np.asarray(self.embeddings @ vector, dtype=float)
        order = self._top_indices(scores, k)
        return self._pack(order, scores, "dense", k, perf_counter() - started)

    def hybrid(self, query: str, k: int = 5) -> RetrievalResult:
        started = perf_counter()
        lexical = self.bm25(query, max(k, 10)).results
        dense = self.dense(query, max(k, 10)).results
        ranks: dict[str, float] = {}
        for rank, item in enumerate(lexical, 1):
            provision_id = str(item.get("provision_id") or item["chunk_id"])
            ranks[provision_id] = ranks.get(provision_id, 0) + 1 / (60 + rank)
        for rank, item in enumerate(dense, 1):
            provision_id = str(item.get("provision_id") or item["chunk_id"])
            ranks[provision_id] = ranks.get(provision_id, 0) + 1 / (60 + rank)
        by_provision = {str(c.source.get("provision_id") or c.chunk_id): c for c in self.chunks}
        items = []
        for provision_id, score in sorted(ranks.items(), key=lambda x: -x[1]):
            c = by_provision[provision_id]
            items.append(
                {
                    "chunk_id": c.chunk_id,
                    "provision_id": provision_id,
                    "title": c.title,
                    "text": c.text,
                    "score": score,
                    "source": c.source,
                    "parent_id": c.parent_id,
                    "related_ids": c.related_ids or [],
                }
            )
            if len(items) >= k:
                break
        return RetrievalResult("hybrid", items, (perf_counter() - started) * 1000)

    def expand_context(self, raw_top_k: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Expand parent/related context without mutating raw retrieval results."""
        by_id = {c.chunk_id: c for c in self.chunks}
        expanded = list(raw_top_k)
        seen = {item.get("chunk_id") for item in expanded}
        for item in raw_top_k:
            for related_id in [item.get("parent_id"), *(item.get("related_ids") or [])]:
                if related_id and related_id in by_id and related_id not in seen:
                    c = by_id[related_id]
                    expanded.append(
                        {
                            "chunk_id": c.chunk_id,
                            "provision_id": str(c.source.get("provision_id") or c.chunk_id),
                            "title": c.title,
                            "text": c.text,
                            "score": 0.0,
                            "source": c.source,
                            "parent_id": c.parent_id,
                            "related_ids": c.related_ids or [],
                            "context_only": True,
                        }
                    )
                    seen.add(related_id)
        return expanded
