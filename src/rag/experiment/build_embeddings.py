from pathlib import Path
import json
import numpy as np
import pandas as pd

from rag.core.registry import embedding_registry

from rag.embeddings.bge_embeddings import BGEEmbedding
from rag.embeddings.e5_embeddings import E5Embedding
from rag.embeddings.openai_embeddings import OpenAIEmbedding

from rag.data.loader import DatasetLoader
from rag.data.chunking import FixedSizeChunker

ARTIFACTS = Path("artifacts")


def main():

    # -------------------------
    # 1. REGISTER MODELS
    # -------------------------
    embedding_registry.register("bge-small", BGEEmbedding)
    embedding_registry.register("e5", E5Embedding)
    embedding_registry.register("openai", OpenAIEmbedding)

    # -------------------------
    # 2. LOAD DATA
    # -------------------------
    loader = DatasetLoader()
    docs = loader.load_all_documents()

    chunker = FixedSizeChunker()
    chunks = chunker.chunk(docs)

    # -------------------------
    # 3. EMBED
    # -------------------------
    embedder = embedding_registry.create("bge-small")

    texts = [c.text for c in chunks]
    vectors = embedder.embed_texts(texts)

    vectors = np.asarray(vectors, dtype="float32")

    # -------------------------
    # 4. SAVE ARTIFACTS
    # -------------------------
    embedding_dir = ARTIFACTS / "embeddings" / "bge"
    embedding_dir.mkdir(parents=True, exist_ok=True)

    np.save(embedding_dir / "vectors.npy", vectors)

    metadata = pd.DataFrame(
        {
            "chunk_id": [c.id for c in chunks],
            "doc_id": [c.doc_id for c in chunks],
            "start": [c.start for c in chunks],
            "end": [c.end for c in chunks],
        }
    )

    metadata.to_parquet(embedding_dir / "metadata.parquet")

    with open(embedding_dir / "config.json", "w") as f:
        json.dump(
            {
                "model": "bge-small",
                "dimension": vectors.shape[1],
                "num_vectors": len(vectors),
            },
            f,
            indent=4,
        )

    print(f"✅ Saved {len(vectors)} embeddings")


if __name__ == "__main__":
    main()