"""
Dense Vector Retriever (FAISS)

Core retrieval engine for RAG system.
"""

from __future__ import annotations

import os
import pickle
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import faiss

from rag.embeddings.base import BaseEmbedding


# ============================================================
# Data structure
# ============================================================

@dataclass
class RetrievedItem:
    id: str
    text: str
    score: float
    metadata: Dict[str, Any]


# ============================================================
# Vector Retriever
# ============================================================

class VectorRetriever:
    """
    FAISS-based dense vector retriever.
    """

    def __init__(
        self,
        embedding_model: BaseEmbedding,
        dimension: int,
        normalize: bool = True,
    ):
        self.embedding_model = embedding_model
        self.dimension = dimension
        self.normalize = normalize

        self.index = faiss.IndexFlatIP(dimension)

        self.text_store: List[str] = []
        self.id_store: List[str] = []
        self.metadata_store: List[Dict[str, Any]] = []

        self._is_fitted = False

    # --------------------------------------------------------
    # Build index
    # --------------------------------------------------------

    def add(
        self,
        ids: List[str],
        texts: List[str],
        embeddings: List[List[float]],
        metadata: Optional[List[Dict[str, Any]]] = None,
    ):
        """
        Add embeddings to FAISS index.
        """

        if metadata is None:
            metadata = [{} for _ in texts]

        vectors = np.array(embeddings, dtype="float32")

        if self.normalize:
            faiss.normalize_L2(vectors)

        self.index.add(vectors)

        self.id_store.extend(ids)
        self.text_store.extend(texts)
        self.metadata_store.extend(metadata)

        self._is_fitted = True

    # --------------------------------------------------------
    # Build from chunks
    # --------------------------------------------------------

    def build_from_chunks(self, embedded_chunks: List[dict]):
        """
        Build FAISS index from embedded chunks.
        """

        ids = []
        texts = []
        vectors = []
        metadata = []

        for item in embedded_chunks:
            chunk = item["chunk"]
            embedding = item["embedding"]

            ids.append(chunk.id)
            texts.append(chunk.text)
            vectors.append(embedding)
            metadata.append(getattr(chunk, "metadata", {}))

        self.add(ids, texts, vectors, metadata)

    # --------------------------------------------------------
    # Search
    # --------------------------------------------------------

    def search(
        self,
        query: str,
        top_k: int = 5,
        filter_fn: Optional[Any] = None,
    ) -> List[RetrievedItem]:
        """
        Perform vector search.
        """

        if not self._is_fitted:
            raise RuntimeError("Index is empty. Add embeddings first.")

        query_vec = self.embedding_model.embed_text(query)
        query_vec = np.array([query_vec], dtype="float32")

        if self.normalize:
            faiss.normalize_L2(query_vec)

        scores, indices = self.index.search(query_vec, top_k * 3)

        results: List[RetrievedItem] = []

        for score, idx in zip(scores[0], indices[0]):

            if idx < 0:
                continue

            item = {
                "id": self.id_store[idx],
                "text": self.text_store[idx],
                "score": float(score),
                "metadata": self.metadata_store[idx],
            }

            if filter_fn and not filter_fn(item):
                continue

            results.append(
                RetrievedItem(**item)
            )

            if len(results) >= top_k:
                break

        return results

    # --------------------------------------------------------
    # Persistence
    # --------------------------------------------------------

    def save(self, path: str):
        """
        Save index + metadata.
        """

        os.makedirs(path, exist_ok=True)

        faiss.write_index(
            self.index,
            os.path.join(path, "index.faiss"),
        )

        with open(
            os.path.join(path, "store.pkl"),
            "wb",
        ) as f:
            pickle.dump(
                {
                    "ids": self.id_store,
                    "texts": self.text_store,
                    "metadata": self.metadata_store,
                    "dimension": self.dimension,
                },
                f,
            )

    # --------------------------------------------------------

    def load(self, path: str):
        """
        Load index + metadata.
        """

        self.index = faiss.read_index(
            os.path.join(path, "index.faiss")
        )

        with open(
            os.path.join(path, "store.pkl"),
            "rb",
        ) as f:
            data = pickle.load(f)

        self.id_store = data["ids"]
        self.text_store = data["texts"]
        self.metadata_store = data["metadata"]

        self._is_fitted = True

    # --------------------------------------------------------

    def __len__(self):
        return len(self.id_store)

    def __repr__(self):
        return (
            f"VectorRetriever("
            f"items={len(self)}, "
            f"dim={self.dimension})"
        )