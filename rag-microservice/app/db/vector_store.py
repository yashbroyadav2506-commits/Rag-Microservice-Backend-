import os
from functools import lru_cache

from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.vectorstores import VectorStore
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import UnexpectedResponse

DB_DIR = os.getenv("CHROMA_DB_DIR", os.path.join(os.getcwd(), "chroma_db"))


def get_vector_store_backend() -> str:
    return os.getenv("VECTOR_STORE", "chroma").strip().lower()


@lru_cache(maxsize=1)
def get_vector_store() -> VectorStore:
    """Returns the configured vector store, reusing its client for this process."""
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    backend = get_vector_store_backend()
    if backend == "chroma":
        os.makedirs(DB_DIR, exist_ok=True)
        return Chroma(persist_directory=DB_DIR, embedding_function=embeddings)

    if backend == "qdrant":
        url = os.getenv("QDRANT_URL")
        api_key = os.getenv("QDRANT_API_KEY")
        if not url or not api_key:
            raise RuntimeError(
                "QDRANT_URL and QDRANT_API_KEY are required when VECTOR_STORE=qdrant."
            )

        collection_name = os.getenv("QDRANT_COLLECTION_NAME", "rag_documents")
        client = QdrantClient(url=url, api_key=api_key)
        if not client.collection_exists(collection_name):
            vector_size = len(embeddings.embed_query("Qdrant collection dimension check"))
            try:
                collection_created = client.create_collection(
                    collection_name=collection_name,
                    vectors_config=models.VectorParams(
                        size=vector_size,
                        distance=models.Distance.COSINE,
                    ),
                )
            except UnexpectedResponse:
                if not client.collection_exists(collection_name):
                    raise
                collection_created = False
            if collection_created:
                client.create_payload_index(
                    collection_name=collection_name,
                    field_name="metadata.user_id",
                    field_schema=models.PayloadSchemaType.KEYWORD,
                )

        return QdrantVectorStore(
            client=client,
            collection_name=collection_name,
            embedding=embeddings,
        )

    raise ValueError("VECTOR_STORE must be either 'chroma' or 'qdrant'.")


def get_user_filter(user_id: str) -> dict[str, str] | models.Filter:
    if get_vector_store_backend() == "qdrant":
        return models.Filter(
            must=[
                models.FieldCondition(
                    key="metadata.user_id",
                    match=models.MatchValue(value=user_id),
                )
            ]
        )
    return {"user_id": user_id}