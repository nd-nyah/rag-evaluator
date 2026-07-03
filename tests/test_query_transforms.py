from rag.retrieval.query_transforms import (
    MultiQueryTransform,
    QueryDecomposer,
)


def fake_multi_llm(prompt: str) -> str:
    return """Insurance fraud reporting
Reporting fraudulent insurance claims
How to report insurance fraud
Insurance fraud investigation
Fraud claim process
"""


def fake_decomposition_llm(prompt: str) -> str:
    return """What is flood coverage?
What happens when a policy is cancelled?
Is there a waiting period?
"""


def test_multi_query_default():

    transformer = MultiQueryTransform(
        llm=None,
        num_queries=5,
    )

    queries = transformer.transform(
        "insurance fraud"
    )

    assert len(queries) == 5
    assert queries[0] == "insurance fraud"


def test_multi_query_llm():

    transformer = MultiQueryTransform(
        llm=fake_multi_llm,
        num_queries=5,
    )

    queries = transformer.transform(
        "insurance fraud"
    )

    assert "Insurance fraud reporting" in queries


def test_decomposition_default():

    transformer = QueryDecomposer()

    queries = transformer.transform(
        "complex question"
    )

    assert queries == ["complex question"]


def test_decomposition_llm():

    transformer = QueryDecomposer(
        llm=fake_decomposition_llm
    )

    queries = transformer.transform(
        "Can I claim flood damage after cancellation?"
    )

    assert len(queries) == 3
    assert queries[0] == "What is flood coverage?"