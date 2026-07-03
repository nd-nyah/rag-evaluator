from rag.core.registry import embedding_registry

# from rag.embeddings.bge_embeddings import BGEEmbedding
# from rag.embeddings.e5_embeddings import E5Embedding
# from rag.embeddings.openai_embeddings import OpenAIEmbedding


def setup_registry():

    embedding_registry.register(
    name="bge",
    cls=BGEEmbedding,
    aliases=[
        "bge-small",
        "bge-base",
        "bge-large",
        "BAAI/bge-small-en-v1.5",
        "BAAI/bge-base-en-v1.5",
        "BAAI/bge-large-en-v1.5",
    ],
    description="BAAI BGE SentenceTransformer embeddings.",
    )

    embedding_registry.register(
    name="e5",
    cls=E5Embedding,
    aliases=[
        "e5-small",
        "e5-base",
        "e5-large",
        "intfloat/e5-small-v2",
        "intfloat/e5-base-v2",
        "intfloat/e5-large-v2",
    ],
    description="SentenceTransformer E5 embeddings.",
    )

    embedding_registry.register(
    name="openai",
    cls=OpenAIEmbedding,
    aliases=[
        "text-embedding-3-small",
        "text-embedding-3-large",
        "ada-002",
    ],
    description=(
        "OpenAI embedding provider."
    ),
    )
    
