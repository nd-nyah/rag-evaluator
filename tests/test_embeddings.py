import numpy as np
import pytest

from rag.embeddings.base import BaseEmbedding
from rag.embeddings.registry import EmbeddingRegistry


# ==========================================================
# Dummy embedding
# ==========================================================

class DummyEmbedding(BaseEmbedding):

    def __init__(self):
        super().__init__(
            model_name="dummy",
            normalize=True,
            batch_size=2,
        )

    def embed_texts(self, texts):
        vectors = []

        for text in texts:
            vectors.append(
                [
                    float(len(text)),
                    1.0,
                    2.0,
                ]
            )

        vectors = self.normalize_vectors(vectors)
        self.validate(vectors)

        return vectors


# ==========================================================
# BaseEmbedding tests
# ==========================================================

def test_single_embedding():

    model = DummyEmbedding()

    vec = model.embed_text("hello")

    assert len(vec) == 3


def test_multiple_embeddings():

    model = DummyEmbedding()

    vectors = model.embed_texts(
        [
            "a",
            "abc",
            "abcdef",
        ]
    )

    assert len(vectors) == 3


def test_normalization():

    model = DummyEmbedding()

    vectors = model.embed_texts(
        [
            "abc"
        ]
    )

    norm = np.linalg.norm(vectors[0])

    assert pytest.approx(norm, rel=1e-5) == 1.0


def test_batch_generator():

    model = DummyEmbedding()

    batches = list(
        model.batch(
            list(range(10))
        )
    )

    assert len(batches) == 5
    assert batches[0] == [0, 1]


# ==========================================================
# Registry tests
# ==========================================================

def test_registry_register():

    registry = EmbeddingRegistry()

    registry.register(
        "dummy",
        DummyEmbedding,
    )

    assert registry.exists("dummy")


def test_registry_alias():

    registry = EmbeddingRegistry()

    registry.register(
        "dummy",
        DummyEmbedding,
        aliases=["test"],
    )

    assert registry.exists("test")


def test_registry_create():

    registry = EmbeddingRegistry()

    registry.register(
        "dummy",
        DummyEmbedding,
    )

    model = registry.create("dummy")

    assert isinstance(
        model,
        DummyEmbedding,
    )


def test_registry_duplicate():

    registry = EmbeddingRegistry()

    registry.register(
        "dummy",
        DummyEmbedding,
    )

    with pytest.raises(ValueError):

        registry.register(
            "dummy",
            DummyEmbedding,
        )


# ==========================================================
# Mock SentenceTransformer
# ==========================================================

class MockSentenceTransformer:

    max_seq_length = 512

    def __init__(
        self,
        *args,
        **kwargs,
    ):
        pass

    def encode(
        self,
        texts,
        **kwargs,
    ):

        return np.ones(
            (
                len(texts),
                4,
            ),
            dtype=np.float32,
        )


# ==========================================================
# BGE tests
# ==========================================================

def test_bge_embedding(monkeypatch):

    import rag.embeddings.bge_embeddings as bge

    monkeypatch.setattr(
        bge,
        "SentenceTransformer",
        MockSentenceTransformer,
    )

    model = bge.BGEEmbedding()

    vectors = model.embed_texts(
        [
            "hello",
            "world",
        ]
    )

    assert len(vectors) == 2
    assert len(vectors[0]) == 4


# ==========================================================
# E5 tests
# ==========================================================

def test_e5_embedding(monkeypatch):

    import rag.embeddings.e5_embeddings as e5

    monkeypatch.setattr(
        e5,
        "SentenceTransformer",
        MockSentenceTransformer,
    )

    model = e5.E5Embedding()

    vectors = model.embed_documents(
        [
            "insurance",
            "fraud",
        ]
    )

    assert len(vectors) == 2
    assert len(vectors[0]) == 4


# ==========================================================
# Mock OpenAI
# ==========================================================

class MockEmbedding:

    def __init__(self):

        self.embedding = [1.0, 2.0, 3.0]


class MockResponse:

    def __init__(self, n):

        self.data = [
            MockEmbedding()
            for _ in range(n)
        ]


class MockEmbeddings:

    def create(
        self,
        model,
        input,
    ):

        return MockResponse(
            len(input)
        )


class MockClient:

    def __init__(
        self,
        *args,
        **kwargs,
    ):

        self.embeddings = MockEmbeddings()


def test_openai_embedding(
    monkeypatch,
):

    import rag.embeddings.openai_embeddings as oa

    monkeypatch.setattr(
        oa,
        "OpenAI",
        MockClient,
    )

    monkeypatch.setenv(
        "OPENAI_API_KEY",
        "fake-key",
    )

    model = oa.OpenAIEmbedding()

    vectors = model.embed_texts(
        [
            "hello",
            "world",
        ]
    )

    assert len(vectors) == 2
    assert len(vectors[0]) == 3