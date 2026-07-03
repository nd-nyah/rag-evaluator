"""
E5 Embedding Provider

Supports the intfloat E5 family of embedding models via
Sentence Transformers.

Recommended models
------------------
- intfloat/e5-small-v2
- intfloat/e5-base-v2
- intfloat/e5-large-v2

E5 models expect prefixes:

Query:
    "query: ..."

Document:
    "passage: ..."
"""

from __future__ import annotations

from typing import List, Optional

from sentence_transformers import SentenceTransformer

from rag.embeddings.base import BaseEmbedding
from rag.embeddings.embedding_registry import embedding_registry


class E5Embedding(BaseEmbedding):
    """
    Local E5 embedding implementation.

    The embed_query() and embed_documents() helpers automatically
    add the required prefixes recommended by the E5 authors.
    """

    DEFAULT_MODEL = "intfloat/e5-base-v2"

    MODEL_DIMENSIONS = {
        "intfloat/e5-small-v2": 384,
        "intfloat/e5-base-v2": 768,
        "intfloat/e5-large-v2": 1024,
    }

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        normalize: bool = True,
        batch_size: int = 32,
        device: Optional[str] = None,
    ):
        super().__init__(
            model_name=model_name,
            normalize=normalize,
            batch_size=batch_size,
        )

        self.device = device

        self.model = SentenceTransformer(
            model_name,
            device=device,
        )

    # ----------------------------------------------------
    # Internal encoder
    # ----------------------------------------------------

    def _encode(
        self,
        texts: List[str],
    ) -> List[List[float]]:

        vectors = []

        for batch in self.batch(texts):

            batch_vectors = self.model.encode(
                batch,
                batch_size=len(batch),
                convert_to_numpy=True,
                normalize_embeddings=False,
                show_progress_bar=False,
            )

            vectors.extend(batch_vectors.tolist())

        vectors = self.normalize_vectors(vectors)

        self.validate(vectors)

        return vectors

    # ----------------------------------------------------
    # BaseEmbedding API
    # ----------------------------------------------------

    def embed_texts(
        self,
        texts: List[str],
    ) -> List[List[float]]:
        """
        Generic embedding.

        Treats every input as a passage.
        """

        passages = [
            f"passage: {text}"
            for text in texts
        ]

        return self._encode(passages)

    # ----------------------------------------------------
    # Retrieval helpers
    # ----------------------------------------------------

    def embed_query(
        self,
        query: str,
    ) -> List[float]:
        """
        Embed a search query.

        Adds the required query prefix.
        """

        return self._encode(
            [f"query: {query}"]
        )[0]

    def embed_queries(
        self,
        queries: List[str],
    ) -> List[List[float]]:

        return self._encode(
            [
                f"query: {q}"
                for q in queries
            ]
        )

    def embed_documents(
        self,
        documents: List[str],
    ) -> List[List[float]]:
        """
        Embed documents/passages.
        """

        return self._encode(
            [
                f"passage: {d}"
                for d in documents
            ]
        )

    # ----------------------------------------------------

    @property
    def dimension(self):

        return self.MODEL_DIMENSIONS.get(
            self.model_name
        )

    # ----------------------------------------------------

    @property
    def max_sequence_length(self):

        return self.model.max_seq_length

    def set_max_sequence_length(
        self,
        value: int,
    ):

        self.model.max_seq_length = value

    # ----------------------------------------------------

    def __repr__(self):

        return (
            "E5Embedding("
            f"model={self.model_name}, "
            f"dimension={self.dimension}, "
            f"batch_size={self.batch_size})"
        )


# ==========================================================
# Registry
# ==========================================================

# embedding_registry.register(
#     name="e5",
#     cls=E5Embedding,
#     aliases=[
#         "e5-small",
#         "e5-base",
#         "e5-large",
#         "intfloat/e5-small-v2",
#         "intfloat/e5-base-v2",
#         "intfloat/e5-large-v2",
#     ],
#     description="SentenceTransformer E5 embeddings.",
# )