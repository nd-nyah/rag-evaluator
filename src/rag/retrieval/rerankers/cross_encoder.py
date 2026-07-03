"""
Cross Encoder Reranker
"""

from __future__ import annotations

from typing import Dict, List

from sentence_transformers import CrossEncoder

from .base import BaseReranker


class CrossEncoderReranker(BaseReranker):

    def __init__(
        self,
        model_name="cross-encoder/ms-marco-MiniLM-L-6-v2",
        top_k=10,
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
        documents: List[Dict],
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