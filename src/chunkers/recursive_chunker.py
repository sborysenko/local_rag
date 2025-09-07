from typing import List
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from src.chunkers.chunker import Chunker


class RecursiveChunker(Chunker):
    def __init__(self, document_name:str, chunk_size: int = 800, chunk_overlap: int = 100):
        self.document_name = document_name
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", " ", ""])

    def split(self, text: str) -> List[Document]:
        return self.splitter.split_documents([Document(page_content=text, metadata={'document': self.document_name})])
