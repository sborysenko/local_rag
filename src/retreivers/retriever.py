from abc import ABC, abstractmethod
from langchain_core.documents import Document

class Retriever(ABC):
    @abstractmethod
    def build(self, documents: list[Document]):
        raise NotImplementedError

    @abstractmethod
    def load(self):
        raise NotImplementedError

    @abstractmethod
    def retrieve(self, query: str, k: int = 5) -> list[Document]:
        raise NotImplementedError
