"""
Base embedding interface for the RAG evaluation framework.

All embedding providers should inherit from BaseEmbedding.

Pipeline:

Document
    ↓
Chunk
    ↓
Embedding Model
    ↓
EmbeddedChunk
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterable, List

import numpy as np

from rag.data.schemas import Chunk


class BaseEmbedding(ABC):
    """
    Base interface for embedding providers.
    """

    def __init__(
        self,
        model_name: str,
        normalize: bool = True,
        batch_size: int = 32,
    ):
        self.model_name = model_name
        self.normalize = normalize
        self.batch_size = batch_size

    # ---------------------------------------------------------
    # Abstract API
    # ---------------------------------------------------------

    @abstractmethod
    def embed_texts(
        self,
        texts: List[str],
    ) -> List[List[float]]:
        """
        Embed a list of texts.

        Must be implemented by subclasses.
        """
        raise NotImplementedError

    # ---------------------------------------------------------
    # Convenience methods
    # ---------------------------------------------------------

    def embed_text(
        self,
        text: str,
    ) -> List[float]:
        return self.embed_texts([text])[0]

    def embed_chunks(
        self,
        chunks: Iterable[Chunk],
    ) -> List[dict]:
        """
        Embed chunk objects while preserving metadata.
        """

        chunks = list(chunks)

        embeddings = self.embed_texts(
            [c.text for c in chunks]
        )

        results = []

        for chunk, vector in zip(chunks, embeddings):
            results.append(
                {
                    "chunk": chunk,
                    "embedding": vector,
                }
            )

        return results

    # ---------------------------------------------------------
    # Utilities
    # ---------------------------------------------------------

    def normalize_vectors(
        self,
        vectors: List[List[float]],
    ) -> List[List[float]]:
        if not self.normalize:
            return vectors

        arr = np.asarray(vectors, dtype=np.float32)

        norm = np.linalg.norm(
            arr,
            axis=1,
            keepdims=True,
        )

        norm[norm == 0] = 1

        arr /= norm

        return arr.tolist()

    def batch(
        self,
        items: List[str],
    ):
        """
        Yield mini-batches.
        """

        for i in range(
            0,
            len(items),
            self.batch_size,
        ):
            yield items[i:i + self.batch_size]

    def validate(
        self,
        vectors: List[List[float]],
    ):
        if len(vectors) == 0:
            raise ValueError(
                "Embedding model returned zero vectors."
            )

        dim = len(vectors[0])

        for vec in vectors:
            if len(vec) != dim:
                raise ValueError(
                    "Embedding dimensions are inconsistent."
                )

    # ---------------------------------------------------------

    def __call__(
        self,
        texts: List[str],
    ):
        vectors = self.embed_texts(texts)

        vectors = self.normalize_vectors(vectors)

        self.validate(vectors)

        return vectors

    # ---------------------------------------------------------

    def __repr__(self):
        return (
            f"{self.__class__.__name__}"
            f"(model={self.model_name})"
        )