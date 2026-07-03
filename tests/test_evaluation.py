from rag.evaluation.retrieval.recall import recall_at_k
from rag.evaluation.retrieval.precision import precision_at_k
from rag.evaluation.retrieval.mrr import mrr
from rag.evaluation.retrieval.ndcg import ndcg_at_k


def test_metrics():

    retrieved = ["A", "B", "C", "D"]
    relevant = {"A", "C"}

    assert recall_at_k(retrieved, relevant, 5) > 0
    assert precision_at_k(retrieved, relevant, 5) > 0
    assert mrr(retrieved, relevant) > 0
    assert ndcg_at_k(retrieved, relevant, 5) > 0