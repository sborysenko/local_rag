import os
import json
from langchain_core.documents import Document
from src.retreivers.hybrid_retreiver import HybridRetriever
from src.retreivers.retriever import Retriever
from src.retreivers.simple_retreiver import SimpleRetriever

_ALPHA = 0.5

RETRIEVERS = ["Simple", "Hybrid"]


class RetrieverEngine:
    def __init__(self, retriever_type: str, embeddings_engine: str, embeddings_model: str, database_root: str, database_name:str, alpha: float = _ALPHA, threshold: float = 0.5):
        self.database_name = database_name
        self.database_path = os.path.join(database_root, database_name)
        os.makedirs(self.database_path, exist_ok=True)

        self.database_root = database_root
        self.retriever_type = retriever_type
        self.embeddings_engine = embeddings_engine
        self.embeddings_model = embeddings_model
        self.alpha = alpha
        self.meta = None
        self.threshold = threshold
        self.retriever = self._get_retriever(retriever_type, embeddings_engine, embeddings_model, self.database_path, alpha, threshold)

    def build_retriever(self, documents: list[Document], documents_metadata: list[dict[str, str]])-> "RetrieverEngine":
        self.retriever.build(documents)
        self.meta = {
            "retriever_type": self.retriever_type,
            "embeddings_engine": self.embeddings_engine,
            "embeddings_model": self.embeddings_model,
            "alpha": self.alpha,
            "documents": documents_metadata
        }
        self._write_metadata(self.database_path, self.meta)
        return self

    def retrieve(self, query: str, k: int = 5) -> list[Document]:
        return self.retriever.retrieve(query, k)

    def _get_retriever(self, retriever_type: str, embeddings_engine: str, embeddings_model: str, database_path: str, alfa: float = _ALPHA, threshold: float = 0.5) -> Retriever:
        if retriever_type == "Simple":
            return SimpleRetriever(embeddings_engine, embeddings_model, database_path, threshold)
        elif retriever_type == "Hybrid":
            return HybridRetriever(embeddings_engine, embeddings_model, database_path, alfa, threshold)
        else:
            raise ValueError(f"Retriever type '{self.retriever_type}' is not implemented.")

    @classmethod
    def load_retriever(cls, database_root: str, database_name: str, threshold: float = 0.5)-> "RetrieverEngine":
        metadata = cls._load_metadata(database_root, database_name)
        engine = RetrieverEngine(metadata["retriever_type"], metadata["embeddings_engine"], metadata["embeddings_model"], database_root, database_name, metadata.get("alpha", _ALPHA), threshold)
        engine.meta = metadata
        engine.retriever.load()
        return engine

    @classmethod
    def _load_metadata(cls, database_root: str, database_name: str)-> dict:
        metadata_path = os.path.join(database_root, database_name, "metadata.json")
        with open(metadata_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
            meta["database_name"] = database_name
            return meta

    @classmethod
    def _write_metadata(cls, db_path: str, meta: dict[str, str]) -> None:
        with open(os.path.join(db_path, "metadata.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
