"""
BGE Embedding Provider

Supports the BAAI BGE family of embedding models via
Sentence Transformers.

Recommended models
------------------
- BAAI/bge-small-en-v1.5
- BAAI/bge-base-en-v1.5
- BAAI/bge-large-en-v1.5
"""

from __future__ import annotations

from typing import List, Optional

from sentence_transformers import SentenceTransformer

from rag.embeddings.base import BaseEmbedding
from rag.embeddings.embedding_registry import embedding_registry


class BGEEmbedding(BaseEmbedding):
    """
    Local BGE embedding implementation.
    """

    DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"

    MODEL_DIMENSIONS = {
        "BAAI/bge-small-en-v1.5": 384,
        "BAAI/bge-base-en-v1.5": 768,
        "BAAI/bge-large-en-v1.5": 1024,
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

    # -----------------------------------------------------

    def embed_texts(
        self,
        texts: List[str],
    ) -> List[List[float]]:

        if not texts:
            return []

        vectors = []

        for batch in self.batch(texts):

            batch_vectors = self.model.encode(
                batch,
                batch_size=len(batch),
                convert_to_numpy=True,
                normalize_embeddings=False,
                show_progress_bar=False,
            )

            vectors.extend(
                batch_vectors.tolist()
            )

        vectors = self.normalize_vectors(vectors)

        self.validate(vectors)

        return vectors

    # -----------------------------------------------------

    @property
    def dimension(self) -> Optional[int]:

        return self.MODEL_DIMENSIONS.get(
            self.model_name
        )

    # -----------------------------------------------------

    @property
    def max_sequence_length(self) -> int:

        return self.model.max_seq_length

    # -----------------------------------------------------

    def set_max_sequence_length(
        self,
        length: int,
    ):

        self.model.max_seq_length = length

    # -----------------------------------------------------

    def __repr__(self):

        return (
            "BGEEmbedding("
            f"model={self.model_name}, "
            f"dimension={self.dimension}, "
            f"batch_size={self.batch_size})"
        )


# ==========================================================
# Registry
# ==========================================================

# embedding_registry.register(
#     name="bge",
#     cls=BGEEmbedding,
#     aliases=[
#         "bge-small",
#         "bge-base",
#         "bge-large",
#         "BAAI/bge-small-en-v1.5",
#         "BAAI/bge-base-en-v1.5",
#         "BAAI/bge-large-en-v1.5",
#     ],
#     description="BAAI BGE SentenceTransformer embeddings.",
# )