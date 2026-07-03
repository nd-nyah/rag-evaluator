from __future__ import annotations

from rag.evaluation.retrieval.recall import recall_at_k
from rag.evaluation.retrieval.precision import precision_at_k
from rag.evaluation.retrieval.mrr import mrr
from rag.evaluation.retrieval.ndcg import ndcg_at_k


class BenchmarkRunner:

    def __init__(self):
        self.results = []

    def evaluate_retrieval(self, retrieved, relevant):

        return {
            "recall@5": recall_at_k(retrieved, relevant, 5),
            "precision@5": precision_at_k(retrieved, relevant, 5),
            "mrr": mrr(retrieved, relevant),
            "ndcg@5": ndcg_at_k(retrieved, relevant, 5),
        }

    def run(self, queries):

        for q in queries:
            result = self.evaluate_retrieval(
                q["retrieved"],
                q["relevant"],
            )

            self.results.append(result)

        return self.results