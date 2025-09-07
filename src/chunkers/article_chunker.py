import re
from langchain_core.documents import Document

from src.chunkers.chunker import Chunker

class ArticleChunker(Chunker):
    def __init__(self, document_name:str):
        self.document_name = document_name

    def split(self, text: str) -> list[Document]:
        """
        Splits the text into chunks, each starting with 'Стаття N.'
        where N is a number.
        """
        # Pattern: "Стаття <number>."
        pattern = r"(Стаття\s+\d+\.)"

        # Split while keeping the delimiter (article heading)
        parts = re.split(pattern, text)

        chunks = []
        # parts will be like: ['', 'Стаття 1.', ' some text...', 'Стаття 2.', ' more text...']
        article = 1
        for i in range(1, len(parts), 2):
            header = parts[i].strip()
            body = parts[i + 1].strip() if i + 1 < len(parts) else ""
            chunks.append(Document(page_content=f"{header} {body}".strip(), metadata={'article': article, 'document': self.document_name}))
            article += 1

        return chunks
