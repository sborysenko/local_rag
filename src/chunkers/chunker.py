from abc import ABC, abstractmethod
from typing import List
from langchain_core.documents import Document

class Chunker(ABC):
    @abstractmethod
    def split(self, text: str) -> List[Document]:
        raise NotImplementedError
