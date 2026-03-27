import os
import re

from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaEmbeddings
from langchain_openai import OpenAIEmbeddings

from src.embeddings.hf_inference_embeddings import HuggingFaceInferenceEmbeddings


class TokenizedEmbeddings(Embeddings):
    def __init__(self, engine: str, model: str):
        self.engine = engine
        self.model = model
        self.embedder = self._get_embedder(engine=engine, model_name=model)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        clean_texts = [self.normalize_doc_text(t) for t in texts]
        vectors = self.embedder.embed_documents(clean_texts)
        return [list(map(float, v)) for v in vectors]

    def embed_query(self, text: str) -> list[float]:
        clean_text = self.normalize_doc_text(text)
        v = self.embedder.embed_query(clean_text)
        return list(map(float, v))

    @staticmethod
    def _get_embedder(engine, model_name):
        if engine == "TokenizedHuggingFaceEmbeddings":
            return HuggingFaceEmbeddings(model_name=model_name)
        elif engine == "TokenizedOllamaEmbeddings":
            return OllamaEmbeddings(model=model_name)
        elif engine == "TokenizedOpenAIEmbeddings":
            return OpenAIEmbeddings(model=model_name, api_key=os.getenv("OPENAI_API_KEY"))
        elif engine == "TokenizedHuggingFaceInferenceEmbeddings":
            return HuggingFaceInferenceEmbeddings(model=model_name)
        else:
            raise ValueError(f"Unknown embeddings engine: {engine}")

    @staticmethod
    def normalize_doc_text(text: str) -> str:
        txt = text.lower()
        txt = re.sub(r"[^\w\s]", " ", txt)
        txt = re.sub(r"\s+", " ", txt).strip()
        return txt
