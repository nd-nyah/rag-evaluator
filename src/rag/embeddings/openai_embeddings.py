"""
OpenAI Embedding Provider
"""

from __future__ import annotations

import os
import time
from typing import List, Optional

from openai import OpenAI

from rag.embeddings.base import BaseEmbedding
from rag.embeddings.embedding_registry import setup_registry


class OpenAIEmbedding(BaseEmbedding):
    """
    OpenAI embedding implementation.

    Example:
        model = OpenAIEmbedding(
            model_name="text-embedding-3-small"
        )

        vectors = model.embed_texts(
            ["hello world"]
        )
    """

    def __init__(
        self,
        model_name: str = "text-embedding-3-small",
        api_key: Optional[str] = None,
        normalize: bool = True,
        batch_size: int = 100,
        max_retries: int = 3,
        retry_delay: float = 2.0,
    ):
        super().__init__(
            model_name=model_name,
            normalize=normalize,
            batch_size=batch_size,
        )

        self.api_key = (
            api_key
            or os.getenv("OPENAI_API_KEY")
        )

        if not self.api_key:
            raise ValueError(
                "OPENAI_API_KEY not configured."
            )

        self.client = OpenAI(
            api_key=self.api_key
        )

        self.max_retries = max_retries
        self.retry_delay = retry_delay

    # --------------------------------------------------
    # Internal API call
    # --------------------------------------------------

    def _embed_batch(
        self,
        texts: List[str],
    ) -> List[List[float]]:

        response = self.client.embeddings.create(
            model=self.model_name,
            input=texts,
        )

        return [
            item.embedding
            for item in response.data
        ]

    # --------------------------------------------------
    # Retry wrapper
    # --------------------------------------------------

    def _embed_batch_retry(
        self,
        texts: List[str],
    ) -> List[List[float]]:

        last_error = None

        for attempt in range(
            self.max_retries
        ):

            try:
                return self._embed_batch(
                    texts
                )

            except Exception as exc:

                last_error = exc

                if (
                    attempt
                    < self.max_retries - 1
                ):
                    sleep_time = (
                        self.retry_delay
                        * (2**attempt)
                    )

                    time.sleep(
                        sleep_time
                    )

        raise RuntimeError(
            f"Embedding request failed "
            f"after {self.max_retries} retries."
        ) from last_error

    # --------------------------------------------------
    # Public embedding API
    # --------------------------------------------------

    def embed_texts(
        self,
        texts: List[str],
    ) -> List[List[float]]:

        if not texts:
            return []

        vectors = []

        for batch in self.batch(texts):

            batch_vectors = (
                self._embed_batch_retry(
                    batch
                )
            )

            vectors.extend(
                batch_vectors
            )

        vectors = self.normalize_vectors(
            vectors
        )

        self.validate(vectors)

        return vectors

    # --------------------------------------------------

    @property
    def dimension(self) -> Optional[int]:
        """
        Known dimensions for current
        OpenAI embedding models.
        """

        mapping = {
            "text-embedding-3-small": 1536,
            "text-embedding-3-large": 3072,
            "text-embedding-ada-002": 1536,
        }

        return mapping.get(
            self.model_name
        )

    # --------------------------------------------------

    def __repr__(self):

        return (
            f"OpenAIEmbedding("
            f"model={self.model_name}, "
            f"batch_size={self.batch_size})"
        )


# # =========================================================
# # Registry Registration
# # =========================================================

# embedding_registry.register(
#     name="openai",
#     cls=OpenAIEmbedding,
#     aliases=[
#         "text-embedding-3-small",
#         "text-embedding-3-large",
#         "ada-002",
#     ],
#     description=(
#         "OpenAI embedding provider."
#     ),
# )