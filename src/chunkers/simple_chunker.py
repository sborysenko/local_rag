from typing import List
from langchain_core.documents import Document

from src.chunkers.chunker import Chunker


class SimpleCharacterChunker(Chunker):
    def __init__(self, document_name:str, chunk_size: int = 800, chunk_overlap: int = 100):
        self.document_name = document_name
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split(self, text: str) -> List[Document]:
        chunks = []
        start = 0
        n = len(text)
        while start < n:
            end = min(start + self.chunk_size, n)
            chunk_text = text[start:end]
            chunks.append(Document(page_content=chunk_text, metadata={'document': self.document_name}))
            start = end - self.chunk_overlap
            if start < 0:
                start = 0
        return chunks
