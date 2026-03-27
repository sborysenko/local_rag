import os

from huggingface_hub import InferenceClient
from langchain_core.embeddings import Embeddings


class HuggingFaceInferenceEmbeddings(Embeddings):
    """LangChain-compatible embeddings via HuggingFace Inference API."""

    def __init__(self, model: str):
        self.model = model
        self.client = InferenceClient(
            provider="hf-inference",
            api_key=os.environ["HF_TOKEN"],
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def _embed(self, text: str) -> list[float]:
        result = self.client.feature_extraction(text, model=self.model)
        # result may be a nested list (batch of 1) or a flat list
        if isinstance(result[0], (list, tuple)):
            return list(map(float, result[0]))
        return list(map(float, result))

    @staticmethod
    def get_models() -> list[str]:
        return [
            "mixedbread-ai/mxbai-embed-large-v1",
            "BAAI/bge-m3",
            "sentence-transformers/all-MiniLM-L6-v2",
        ]
