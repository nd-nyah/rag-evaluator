from __future__ import annotations

from typing import List

from rag.data.schemas import Document, Chunk


class FixedSizeChunker:
    """
    Splits text into fixed-size chunks.
    """

    def __init__(self, chunk_size: int = 500, overlap: int = 50):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, docs: List[Document]) -> List[Chunk]:
        chunks = []

        for doc in docs:
            text = doc.text
            start = 0
            idx = 0

            while start < len(text):
                end = min(start + self.chunk_size, len(text))
                chunk_text = text[start:end]

                chunks.append(
                    Chunk(
                        id=f"{doc.id}_{idx}",
                        doc_id=doc.id,
                        text=chunk_text,
                        start=start,
                        end=end,
                        metadata=doc.metadata,
                    )
                )

                idx += 1
                start += self.chunk_size - self.overlap

        return chunks


class SlidingWindowChunker(FixedSizeChunker):
    """
    Same as fixed but emphasizes overlap-based continuity.
    """
    pass