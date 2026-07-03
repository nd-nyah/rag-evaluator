from pathlib import Path
import json
import numpy as np
import faiss

ARTIFACTS = Path("artifacts")

# -----------------------------------
# Load embeddings (source of truth)
# -----------------------------------

vectors = np.load(
    ARTIFACTS / "embeddings" / "bge" / "vectors.npy"
)

metadata = np.load(
    ARTIFACTS / "embeddings" / "bge" / "metadata.npy",
    allow_pickle=True,
) if (ARTIFACTS / "embeddings" / "bge" / "metadata.npy").exists() else None


# -----------------------------------
# Build FAISS index
# -----------------------------------

faiss.normalize_L2(vectors)

index = faiss.IndexFlatIP(vectors.shape[1])
index.add(vectors)

# -----------------------------------
# Save FAISS artifacts
# -----------------------------------

faiss_dir = ARTIFACTS / "vectordb" / "faiss"
faiss_dir.mkdir(parents=True, exist_ok=True)

faiss.write_index(index, str(faiss_dir / "index.faiss"))

# IDs MUST come from embedding stage
ids = np.arange(len(vectors))
np.save(faiss_dir / "ids.npy", ids)

with open(faiss_dir / "config.json", "w") as f:
    json.dump(
        {
            "metric": "inner_product",
            "dimension": vectors.shape[1],
            "num_vectors": len(vectors),
        },
        f,
        indent=4,
    )

print(f"Indexed {index.ntotal} vectors.")