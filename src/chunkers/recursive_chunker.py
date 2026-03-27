from typing import List

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from src.chunkers.chunker import Chunker


class RecursiveChunker(Chunker):
    def __init__(self, document_name:str, document_id: str, chunk_size: int = 800, chunk_overlap: int = 100):
        self.document_name = document_name
        self.document_id = document_id
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", " ", ""])

    def split(self, text: str) -> list[Document]:
        docs = self.splitter.split_documents([Document(page_content=text, metadata={'document': self.document_name})])
        for idx, doc in enumerate(docs, start=1):
            doc.metadata['id'] = f"{self.document_id}_{idx}"
        return docs