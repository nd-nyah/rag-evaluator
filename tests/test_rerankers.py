import numpy as np

from rag.retrieval.rerankers.base import BaseReranker


class DummyReranker(BaseReranker):

    def rerank(self, query, docs):

        for i, d in enumerate(docs):
            d["rerank_score"] = len(d["text"])

        return sorted(
            docs,
            key=lambda x: x["rerank_score"],
            reverse=True,
        )


def test_dummy_reranker():

    docs = [
        {"id": "1", "text": "short"},
        {"id": "2", "text": "very very long document"},
    ]

    r = DummyReranker()

    results = r.rerank(
        "insurance",
        docs,
    )

    assert results[0]["id"] == "2"


def test_empty():

    r = DummyReranker()

    assert r.rerank("abc", []) == []