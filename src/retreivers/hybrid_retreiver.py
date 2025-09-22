from langchain_core.documents import Document

from src.retreivers.retriever import Retriever


class HybridRetriever(Retriever):
    def __init__(self):
        pass

    def retrieve(self, query: str, k: int = 5) -> list[Document]:
        pass