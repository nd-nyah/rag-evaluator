from rag.core.factory import ComponentFactory
from rag.evaluation.benchmark_runner import BenchmarkRunner


def run():

    factory = ComponentFactory()

    retriever = factory.build_vector_retriever()

    queries = [
        {
            "query": "What is insurance fraud?",
            "retrieved": ["doc1", "doc2"],
            "relevant": {"doc1"},
        }
    ]

    runner = BenchmarkRunner()

    return runner.run(queries)


def main():

    results = run()

    for result in results:
        print(result)