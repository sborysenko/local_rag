from typing import List
from langchain_core.documents import Document
from src.chunkers.article_split_chunker import ArticleSplitChunker
from src.chunkers.numbering_list_chunker import NumberingListChunker
from src.chunkers.recursive_chunker import RecursiveChunker

algorithms = ["Recursive", "Article split", "Numbering split"]

class ChunkEngine:
    def __init__(self, document_name:str, document_id: str, algorithm: str, chunk_size: int = 1000, chunk_overlap: int = 100):
        self.chunker = self._get_chunker(document_name, document_id, algorithm, chunk_size, chunk_overlap)

    @staticmethod
    def get_chunkers():
        return algorithms

    def split(self, text: str) -> List[Document]:
        return self.chunker.split(text)

    def _get_chunker(self, document_name:str, document_id: str, algorithm: str, chunk_size: int, chunk_overlap: int):
        if algorithm == "Recursive":
            return RecursiveChunker(document_name, document_id, chunk_size, chunk_overlap)
        elif algorithm == "Article split":
            return ArticleSplitChunker(document_name, document_id, chunk_size)
        elif algorithm == "Numbering split":
            return NumberingListChunker(document_name, document_id, chunk_size)
        else:
            raise NotImplementedError