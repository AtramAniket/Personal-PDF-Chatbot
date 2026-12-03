from app.core.config import settings

from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings


embeddings = OllamaEmbeddings(
    model=settings.embedding_model,
    base_url=settings.ollama_base_url,
)

vector_store = Chroma(
    embedding_function=embeddings,
    persist_directory=settings.chroma_path,
    collection_name=settings.collection_name,
    collection_metadata={"hnsw:space": "cosine"},
)
