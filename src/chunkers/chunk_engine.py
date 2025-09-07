from typing import List
from langchain_core.documents import Document
from src.chunkers.article_chunker import ArticleChunker
from src.chunkers.article_split_chunker import ArticleSplitChunker
from src.chunkers.recursive_chunker import RecursiveChunker
from src.chunkers.simple_chunker import SimpleCharacterChunker

algorithms = ["Recursive", "Simple", "Article", "Article split"]

class ChunkEngine:
    def __init__(self, document_name:str, algorithm: str, chunk_size: int = 800, chunk_overlap: int = 100):
        self.chunker = self._get_chunker(document_name, algorithm, chunk_size, chunk_overlap)

    @staticmethod
    def get_chunkers():
        return algorithms

    def split(self, text: str) -> List[Document]:
        return self.chunker.split(text)

    def _get_chunker(self, document_name:str, algorithm: str, chunk_size: int = 800, chunk_overlap: int = 100):
        if algorithm == "Recursive":
            return RecursiveChunker(document_name, chunk_size, chunk_overlap)
        elif algorithm == "Simple":
            return SimpleCharacterChunker(document_name, chunk_size, chunk_overlap)
        elif algorithm == "Article":
            return ArticleChunker(document_name)
        elif algorithm == "Article split":
            return ArticleSplitChunker(document_name)
        else:
            raise NotImplementedError