"""
Embedding module public API.

Importing this package does NOT register anything.
It only exposes classes.
"""

from rag.embeddings.base import BaseEmbedding
from rag.embeddings.openai_embeddings import OpenAIEmbedding
from rag.embeddings.bge_embeddings import BGEEmbedding
from rag.embeddings.e5_embeddings import E5Embedding

__all__ = [
    "BaseEmbedding",
    "OpenAIEmbedding",
    "BGEEmbedding",
    "E5Embedding",
]