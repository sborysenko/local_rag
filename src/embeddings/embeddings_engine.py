import os

from langchain_chroma import Chroma
from langchain_community.embeddings import OpenAIEmbeddings
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaEmbeddings

huggingface_embeddings_models = ["sentence-transformers/all-MiniLM-L6-v2", "sentence-transformers/all-mpnet-base-v2", "intfloat/e5-base-v2"]

class EmbeddingsEngine:
    def __init__(self, db_path: str, engine: str, model_name: str):
        self.db_path = db_path
        self.embeddings = self._build_embeddings(engine, model_name)
        # lazy init vectorstore
        self.vs = Chroma(persist_directory=db_path, embedding_function=self.embeddings)

    def build(self, docs: list[Document]):
        Chroma.from_documents(documents=docs, embedding=self.embeddings, persist_directory=self.db_path)

    def find_chunks(self, query: str, k: int = 5) -> list[Document]:
        docs = []
        results = self.vs.similarity_search_with_score(query, k=k)
        for result in results:
            doc = result[0]
            doc.metadata["score"] = result[1]
            docs.append(doc)
        return docs

    @staticmethod
    def sort_chunks(chunks: list[Document])->list[Document]:
        # Step 1: Remove duplicates (keep only best score per article)
        best_chunks = {}
        for doc in chunks:
            article = doc.metadata.get("article")
            score = doc.metadata.get("score", float("-inf"))

            # Keep doc only if it's the first one OR has a higher score
            if article not in best_chunks or score > best_chunks[article].metadata["score"]:
                best_chunks[article] = doc

        # Step 2: Sort unique docs by score (descending)
        sorted_docs = sorted(best_chunks.values(), key=lambda d: d.metadata["score"], reverse=True)

        # Step 3: Take top K
        return sorted_docs

    @staticmethod
    def top_chunks(chunks: list[Document], k:int=5)->list[Document]:
        # Step 3: Take top K
        return EmbeddingsEngine.sort_chunks(chunks)[:k]

    @staticmethod
    def get_huggingface_models():
        return EmbeddingsEngine._get_models("HUGGING_EMBEDDINGS")

    @staticmethod
    def get_ollama_models():
        return EmbeddingsEngine._get_models("OLLAMA_EMBEDDINGS")

    @staticmethod
    def _get_models(key: str):
        models = os.getenv(key)
        model_names = [model.strip() for model in models.split(',')]
        return model_names


    def _build_embeddings(self, engine: str, model_name: str):
        if engine == "HuggingFaceEmbeddings":
            return HuggingFaceEmbeddings(model_name=model_name or "sentence-transformers/all-MiniLM-L6-v2")
        elif engine == "OllamaEmbeddings":
            return OllamaEmbeddings(model=model_name or "nomic-embed-text")
        elif engine == "OpenAIEmbeddings":
            return OpenAIEmbeddings(
                model=model_name or "text-embedding-3-small",
                api_key=os.getenv("OPENAI_API_KEY"),
            )
        else:
            raise ValueError(f"Unknown embeddings engine: {engine}")
