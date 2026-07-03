"""
BGE Reranker

Uses:
    BAAI/bge-reranker-base
    BAAI/bge-reranker-large
"""

from __future__ import annotations

from typing import Any, Dict, List

from sentence_transformers import CrossEncoder

from .base import BaseReranker


class BGEReranker(BaseReranker):

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-base",
        top_k: int = 10,
        device=None,
    ):
        super().__init__(top_k)

        self.model = CrossEncoder(
            model_name,
            device=device,
        )

    def rerank(
        self,
        query: str,
        documents: List[Dict[str, Any]],
    ):

        if not documents:
            return []

        pairs = [
            (query, d["text"])
            for d in documents
        ]

        scores = self.model.predict(pairs)

        reranked = []

        for doc, score in zip(documents, scores):
            item = dict(doc)
            item["rerank_score"] = float(score)
            reranked.append(item)

        reranked.sort(
            key=lambda x: x["rerank_score"],
            reverse=True,
        )

        return reranked[: self.top_k]