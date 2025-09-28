import os

from langchain_core.documents import Document

from src.embeddings.embeddings_engine import EmbeddingsEngine
from src.retreivers.retriever import Retriever



class SimpleRetriever(Retriever):
    def __init__(self, embeddings_engine: str, embeddings_model: str, database_path:str, threshold: float = 0.5):
        database_name = os.path.join(database_path, "chroma")
        self.embeddings_engine = EmbeddingsEngine(database_name, embeddings_engine, embeddings_model, threshold)

    def build(self, documents: list[Document]):
        self.embeddings_engine.build(documents)

    def load(self):
        pass

    def retrieve(self, query, k: int = 5) -> list[Document]:
        return self.embeddings_engine.find_chunks(query, k)