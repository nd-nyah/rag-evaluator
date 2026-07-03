from __future__ import annotations

from rag.embeddings.registry import embedding_registry
from rag.generation.llm import FakeLLM, LLMGenerator
from rag.retrieval.retrievers.vector import VectorRetriever


class ComponentFactory:
    """
    Builds configured RAG components.
    """

    def __init__(self):
        # Use the global registry that providers register themselves into.
        self.embedding_registry = embedding_registry

    # -----------------------------------------------------
    # Embeddings
    # -----------------------------------------------------

    def build_embedder(self, name: str = "bge-small"):
        return self.embedding_registry.create(name)

    # -----------------------------------------------------
    # Retriever
    # -----------------------------------------------------

    def build_vector_retriever(
        self,
        embedder_name: str = "bge-small",
    ):

        embedder = self.build_embedder(embedder_name)

        return VectorRetriever(
            embedding_model=embedder,
            dimension=embedder.dimension,
        )

    # -----------------------------------------------------
    # Generator
    # -----------------------------------------------------

    def build_generator(self):

        llm = FakeLLM()

        return LLMGenerator(llm)