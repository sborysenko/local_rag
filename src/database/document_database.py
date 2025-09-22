import pickle
import numpy as np
from rank_bm25 import BM25Okapi
from langchain_ollama import OllamaEmbeddings


class DocumentDatabase:
    def __init__(self,
                 doc_name: str,
                 chunking_strategy: str = "by_articles",
                 embedding_model: str = "hf.co/bartowski/nomic-embed-text-v1.5-GGUF:Q4_K_M",
                 embedding_engine: str = "OllamaEmbeddings"):
        """
        :param doc_name: Назва документа (наприклад: "Закон України про військовий обов’язок")
        :param chunking_strategy: Алгоритм розбиття на чанки ("by_articles", "by_paragraphs", ...)
        :param embedding_model: Яка модель використовується для побудови ембедінгів
        :param embedding_engine: Який движок використовується (OllamaEmbeddings, OpenAI, HuggingFace, ...)
        """
        self.doc_name = doc_name
        self.chunking_strategy = chunking_strategy
        self.embedding_model_name = embedding_model
        self.embedding_engine = embedding_engine

        self.embeddings_model = OllamaEmbeddings(model=embedding_model) \
            if embedding_engine == "OllamaEmbeddings" else None

        self.bm25 = None
        self.embeddings = None
        self.docs = []

    def build(self, docs: list):
        """Створює BM25 + embeddings для списку документів"""
        self.docs = docs
        tokenized = [self._clean_query(doc) for doc in docs]
        self.bm25 = BM25Okapi(tokenized)
        self.embeddings = np.array(self.embeddings_model.embed_documents(docs))

    def save(self, path: str):
        """Зберігає базу з метаінформацією на диск"""
        payload = {
            "docs": self.docs,
            "bm25": self.bm25,
            "embeddings": self.embeddings,
            "meta": {
                "doc_name": self.doc_name,
                "chunking_strategy": self.chunking_strategy,
                "embedding_model": self.embedding_model_name,
                "embedding_engine": self.embedding_engine,
            }
        }
        with open(path, "wb") as f:
            pickle.dump(payload, f)

    def load(self, path: str):
        """Завантажує базу з диску"""
        with open(path, "rb") as f:
            payload = pickle.load(f)
            self.docs = payload["docs"]
            self.bm25 = payload["bm25"]
            self.embeddings = payload["embeddings"]

            meta = payload.get("meta", {})
            self.doc_name = meta.get("doc_name", "Unknown")
            self.chunking_strategy = meta.get("chunking_strategy", "Unknown")
            self.embedding_model_name = meta.get("embedding_model", "Unknown")
            self.embedding_engine = meta.get("embedding_engine", "Unknown")

    def get_meta(self) -> dict:
        """Повертає метаінформацію про базу"""
        return {
            "doc_name": self.doc_name,
            "chunking_strategy": self.chunking_strategy,
            "embedding_model": self.embedding_model_name,
            "embedding_engine": self.embedding_engine,
            "num_chunks": len(self.docs)
        }

    def _clean_query(self, text: str) -> list:
        stopwords = {"та", "і", "або", "в", "на", "до", "з", "про", "за"}
        tokens = text.lower().split()
        return [t for t in tokens if t not in stopwords]
