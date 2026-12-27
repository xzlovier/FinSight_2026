"""Hybrid RAG retriever combining dense embeddings and BM25 via Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from src.rag.chunker import DocumentChunk

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


@dataclass
class RetrievedChunk:
    """A retrieved DocumentChunk with dense, BM25, and fused RRF scores."""

    chunk: DocumentChunk
    score: float
    dense_sim: float = 0.0
    bm25_score: float = 0.0
    dense_rank: Optional[int] = None
    bm25_rank: Optional[int] = None


class HybridRetriever:
    """Section/table-aware retriever supporting dense-only, BM25-only, and RRF hybrid search."""

    def __init__(self, chunks: list[DocumentChunk], rrf_k: int = 60, n_components: int = 24) -> None:
        if not chunks:
            raise ValueError("Cannot build HybridRetriever with an empty chunk list.")
        self.chunks = chunks
        self.rrf_k = rrf_k

        corpus_texts = [c.text for c in chunks]
        tokenized_corpus = [_tokenize(t) for t in corpus_texts]
        self._bm25 = BM25Okapi(tokenized_corpus)

        # Deterministic local dense semantic space (TF-IDF -> SVD -> L2-normalized vectors)
        self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True, stop_words="english")
        tfidf_matrix = self._vectorizer.fit_transform(corpus_texts)
        max_dim = max(2, min(n_components, tfidf_matrix.shape[0] - 1, tfidf_matrix.shape[1] - 1))
        self._svd = TruncatedSVD(n_components=max_dim, random_state=42)
        dense_raw = self._svd.fit_transform(tfidf_matrix)
        self._dense_matrix = normalize(dense_raw, norm="l2")

    def _embed_query(self, query: str) -> np.ndarray:
        vec = self._vectorizer.transform([query])
        reduced = self._svd.transform(vec)
        return normalize(reduced, norm="l2")[0]

    def _matching_indices(
        self,
        firm_id: Optional[str] = None,
        fy: Optional[str] = None,
        section: Optional[str] = None,
        chunk_type: Optional[str] = None,
    ) -> list[int]:
        indices: list[int] = []
        for idx, chunk in enumerate(self.chunks):
            if firm_id and chunk.firm_id.lower() != firm_id.lower():
                continue
            if fy and chunk.fy.lower() != fy.lower():
                continue
            if section and section.lower() not in chunk.section.lower():
                continue
            if chunk_type and chunk.chunk_type != chunk_type:
                continue
            indices.append(idx)
        return indices

    def retrieve_dense(
        self,
        query: str,
        top_k: int = 5,
        firm_id: Optional[str] = None,
        fy: Optional[str] = None,
        section: Optional[str] = None,
        chunk_type: Optional[str] = None,
    ) -> list[RetrievedChunk]:
        """Retrieve top-k chunks by dense cosine similarity."""
        valid_idx = self._matching_indices(firm_id=firm_id, fy=fy, section=section, chunk_type=chunk_type)
        if not valid_idx:
            return []

        q_vec = self._embed_query(query)
        sims = self._dense_matrix[valid_idx] @ q_vec
        order = np.argsort(-sims)[:top_k]
        return [
            RetrievedChunk(
                chunk=self.chunks[valid_idx[pos]],
                score=float(sims[pos]),
                dense_sim=float(sims[pos]),
                dense_rank=rank + 1,
            )
            for rank, pos in enumerate(order)
        ]

    def retrieve_bm25(
        self,
        query: str,
        top_k: int = 5,
        firm_id: Optional[str] = None,
        fy: Optional[str] = None,
        section: Optional[str] = None,
        chunk_type: Optional[str] = None,
    ) -> list[RetrievedChunk]:
        """Retrieve top-k chunks using BM25 lexical scoring."""
        valid_idx = self._matching_indices(firm_id=firm_id, fy=fy, section=section, chunk_type=chunk_type)
        if not valid_idx:
            return []

        tokens = _tokenize(query)
        all_scores = self._bm25.get_scores(tokens)
        subset_scores = np.array([all_scores[i] for i in valid_idx], dtype=float)
        order = np.argsort(-subset_scores)[:top_k]
        return [
            RetrievedChunk(
                chunk=self.chunks[valid_idx[pos]],
                score=float(subset_scores[pos]),
                bm25_score=float(subset_scores[pos]),
                bm25_rank=rank + 1,
            )
            for rank, pos in enumerate(order)
        ]

    def retrieve_hybrid(
        self,
        query: str,
        top_k: int = 5,
        firm_id: Optional[str] = None,
        fy: Optional[str] = None,
        section: Optional[str] = None,
        chunk_type: Optional[str] = None,
        candidate_pool: int = 20,
    ) -> list[RetrievedChunk]:
        """Fuse dense vector search and BM25 rankings via Reciprocal Rank Fusion (RRF)."""
        valid_idx = self._matching_indices(firm_id=firm_id, fy=fy, section=section, chunk_type=chunk_type)
        if not valid_idx:
            return []

        pool = max(top_k, min(candidate_pool, len(valid_idx)))
        dense_hits = self.retrieve_dense(
            query, top_k=pool, firm_id=firm_id, fy=fy, section=section, chunk_type=chunk_type
        )
        bm25_hits = self.retrieve_bm25(
            query, top_k=pool, firm_id=firm_id, fy=fy, section=section, chunk_type=chunk_type
        )

        merged: dict[str, RetrievedChunk] = {}
        for item in dense_hits:
            cid = item.chunk.chunk_id
            rrf_part = 1.0 / (self.rrf_k + (item.dense_rank or pool))
            merged[cid] = RetrievedChunk(
                chunk=item.chunk,
                score=rrf_part,
                dense_sim=item.dense_sim,
                dense_rank=item.dense_rank,
            )

        for item in bm25_hits:
            if item.bm25_score <= 0.0:
                continue
            cid = item.chunk.chunk_id
            rrf_part = 1.0 / (self.rrf_k + (item.bm25_rank or pool))
            if cid in merged:
                merged[cid].score += rrf_part
                merged[cid].bm25_score = item.bm25_score
                merged[cid].bm25_rank = item.bm25_rank
            else:
                merged[cid] = RetrievedChunk(
                    chunk=item.chunk,
                    score=rrf_part,
                    bm25_score=item.bm25_score,
                    bm25_rank=item.bm25_rank,
                )

        ranked = sorted(merged.values(), key=lambda x: x.score, reverse=True)
        return ranked[:top_k]
