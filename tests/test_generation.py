from rag.data.loader import DatasetLoader
from rag.generation.llm import FakeLLM, LLMGenerator
from rag.generation.citations import add_citations
from rag.generation.prompts import build_prompt


def test_loader():

    loader = DatasetLoader()
    docs = loader.load_all_documents()

    assert isinstance(docs, list)


def test_generation_pipeline():

    loader = DatasetLoader()
    docs = loader.load_all_documents()

    assert len(docs) > 0

    filtered = [
        d for d in docs
        if d.text
    ]

    assert len(filtered) > 0

    context = "\n".join(
        d.text for d in filtered[:5]
    )

    llm = FakeLLM()
    gen = LLMGenerator(llm)

    answer = gen.generate(
        "What is insurance fraud in claims processing?",
        context,
    )

    assert isinstance(answer, str)
    assert len(answer) > 0


def test_citations():

    docs = [
        {"source": "a.pdf"},
        {"source": "b.pdf"},
    ]

    result = add_citations("Answer", docs)

    assert "[1]" in result
    assert "a.pdf" in result


def test_prompt():

    prompt = build_prompt(
        question="What is insurance fraud?",
        context="Insurance fraud is illegal.",
    )

    assert "What is insurance fraud?" in prompt
    assert "Insurance fraud is illegal." in prompt
    assert "Answer" in prompt
    assert "Context" in prompt