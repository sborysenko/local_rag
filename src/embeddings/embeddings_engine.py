import os

from langchain_chroma import Chroma
from langchain_community.embeddings import OpenAIEmbeddings
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaEmbeddings

from src.embeddings.hf_inference_embeddings import HuggingFaceInferenceEmbeddings
from src.embeddings.tokenized_embeddings import TokenizedEmbeddings


class EmbeddingsEngine:
    def __init__(self, db_path: str, engine: str, model_name: str, threshold: float = 0.5):
        self.db_path = db_path
        self.embeddings = self._build_embedder(engine, model_name)
        self.threshold = threshold
        # lazy init vectorstore
        self.vs = Chroma(persist_directory=db_path, embedding_function=self.embeddings)


    def build(self, docs: list[Document]):
        Chroma.from_documents(documents=docs, embedding=self.embeddings, persist_directory=self.db_path)

    def find_chunks(self, query: str, k: int = 5, use_threshold: bool = True) -> list[Document]:
        # Dense distances (Euclidean) are converted to similarities with 1/(1+dist).
        docs = []
        results = self.vs.similarity_search_with_score(query, k=k)
        for result in results:
            doc = result[0]
            doc.metadata["score"] = 1.0 / (1.0 + float(result[1]))
            if (not use_threshold) or doc.metadata["score"] >= self.threshold:
                docs.append(doc)
        return docs

    def get_document(self, id: str) -> Document:
        documents = self.vs.get_by_ids([id])
        if len(documents) > 0:
            return documents[0]
        raise Exception("Document not found")

    def get_documents(self, ids: list[str]) -> list[Document]:
        documents = []
        for id in ids:
            documents.extend(self.vs.get_by_ids([id]))
        return documents

    @staticmethod
    def sort_chunks(chunks: list[Document])->list[Document]:
        sorted_chunks = sorted(chunks, key=lambda doc: doc.metadata.get("score", 0), reverse=True)
        return sorted_chunks

    @staticmethod
    def top_chunks(chunks: list[Document], k: int = 5) -> list[Document]:
        # Step 3: Take top K
        return EmbeddingsEngine.sort_chunks(chunks)[:k]

    def get_documents_metadata(self)-> list[dict[str, str]]:
        return self.vs.get(include=["metadatas"])

    @staticmethod
    def get_huggingface_models():
        return EmbeddingsEngine._get_models("HUGGING_EMBEDDINGS")

    @staticmethod
    def get_ollama_models():
        return EmbeddingsEngine._get_models("OLLAMA_EMBEDDINGS")

    @staticmethod
    def get_hf_inference_models():
        return HuggingFaceInferenceEmbeddings.get_models()

    @staticmethod
    def _get_models(key: str):
        models = os.getenv(key)
        model_names = [model.strip() for model in models.split(',')]
        return model_names

    @staticmethod
    def _build_embedder(engine: str, model_name: str) -> Embeddings:
        if engine == "HuggingFaceEmbeddings":
            return HuggingFaceEmbeddings(model_name=model_name)
        elif engine == "OllamaEmbeddings":
            return OllamaEmbeddings(model=model_name)
        elif engine == "OpenAIEmbeddings":
            return OpenAIEmbeddings(model=model_name, api_key=os.getenv("OPENAI_API_KEY"))
        elif engine == "HuggingFaceInferenceEmbeddings":
            return HuggingFaceInferenceEmbeddings(model=model_name)
        elif engine.startswith("Tokenized"):
            return TokenizedEmbeddings(engine=engine, model=model_name)
        else:
            raise ValueError(f"Unknown embeddings engine: {engine}")
