from rag.training.synthetic_data import SyntheticQueryGenerator
from rag.training.evaluation_set_builder import EvaluationSetBuilder
from rag.training.fine_tuning import FineTuner


def test_synthetic_generation():

    docs = [
        {"text": "Insurance fraud involves false claims.", "id": "1"},
        {"text": "GDPR protects personal data.", "id": "2"},
    ]

    gen = SyntheticQueryGenerator(docs)

    data = gen.generate(5)

    assert isinstance(data, list)
    assert len(data) > 0


def test_eval_builder():

    docs = [
        {"text": "Policy requires validation.", "id": "p1"},
    ]

    builder = EvaluationSetBuilder()

    dataset = builder.build_retrieval_set(docs)

    assert dataset[0]["relevant"] == ["p1"]


def test_finetuner():

    ft = FineTuner()

    result = ft.train([{"x": 1}, {"x": 2}])

    assert result["status"] == "trained"