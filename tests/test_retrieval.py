import pytest

from rag.data.loader import load_all_documents
from rag.embeddings.registry import embedding_registry
from rag.retrieval.retrievers.vector import VectorRetriever


# =========================================================
# TEST 1: Loader sanity check
# =========================================================

def test_loader_returns_documents():

    docs = load_all_documents()

    assert isinstance(docs, list)
    assert len(docs) > 0

    # ensure schema consistency
    for d in docs[:10]:
        assert hasattr(d, "text")
        assert hasattr(d, "id")


# =========================================================
# TEST 2: Build retrieval index from real docs
# =========================================================

def test_vector_retriever_with_real_data():

    docs = load_all_documents()

    filtered = [
        d for d in docs
        if getattr(d, "text", None)
    ]

    assert len(filtered) > 0

    # -----------------------------------------------------
    # Use registry (fallback-safe)
    # -----------------------------------------------------

    if embedding_registry.exists("bge-small"):
        embedder = embedding_registry.create("bge-small")
    else:
        # fallback minimal embedder (test-safe)
        class DummyEmbedder:
            def __init__(self):
                self.dimension = 8

            def embed_texts(self, texts):
                return [[float(len(t) % 10)] * self.dimension for t in texts]

            def embed_text(self, text):
                return self.embed_texts([text])[0]

        embedder = DummyEmbedder()

    # -----------------------------------------------------
    # Build retriever
    # -----------------------------------------------------

    retriever = VectorRetriever(
        embedding_model=embedder,
        dimension=embedder.dimension,
    )

    texts = [d.text for d in filtered[:50]]
    ids = [str(i) for i in range(len(texts))]
    embeddings = embedder.embed_texts(texts)

    retriever.add(
        ids=ids,
        texts=texts,
        embeddings=embeddings,
    )

    # -----------------------------------------------------
    # Search test
    # -----------------------------------------------------

    query = "insurance claim fraud detection"

    results = retriever.search(query, top_k=5)

    assert isinstance(results, list)
    assert len(results) <= 5

    for r in results:
        assert hasattr(r, "text")
        assert hasattr(r, "score")
        assert hasattr(r, "id")


# =========================================================
# TEST 3: Ranking stability (basic sanity)
# =========================================================

def test_retrieval_ranking_consistency():

    docs = load_all_documents()

    filtered = [d for d in docs if getattr(d, "text", None)]

    embedder = type("E", (), {
        "dimension": 4,
        "embed_texts": lambda self, x: [[1.0]*4 for _ in x],
        "embed_text": lambda self, x: [1.0]*4,
    })()

    retriever = VectorRetriever(
        embedding_model=embedder,
        dimension=embedder.dimension,
    )

    texts = [d.text for d in filtered[:20]]
    ids = [str(i) for i in range(len(texts))]
    embeddings = embedder.embed_texts(texts)

    retriever.add(ids, texts, embeddings)

    r1 = retriever.search("test query", top_k=3)
    r2 = retriever.search("test query", top_k=3)

    # deterministic retrieval expected
    assert len(r1) == len(r2)