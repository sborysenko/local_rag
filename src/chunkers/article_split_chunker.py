import re

from langchain_core.documents import Document

from src.chunkers.chunker import Chunker


class ArticleSplitChunker(Chunker):
    def __init__(self, document_name:str, document_id: str, chunk_size: int = 1000):
        self.document_name = document_name
        self.document_id = document_id
        self.chunk_size = chunk_size

    def split(self, text: str) -> list[Document]:
        pattern = r"(Стаття\s+\d+\.)"

        # Split while keeping the delimiter (article heading)
        parts = re.split(pattern, text)

        chunks:list[Document] = []
        article = 1
        for i in range(1, len(parts), 2):
            header = parts[i].strip()
            body = parts[i + 1].strip() if i + 1 < len(parts) else ""
            chunks.append(Document(page_content=f"{header} {body}".strip(), metadata={'article': article, 'document': self.document_name}))
            article += 1

        # Step 2: Split long chunks further
        final_chunks = []
        for chunk in chunks:
            if len(chunk.page_content) <= self.chunk_size:
                final_chunks.append(chunk)
            else:
                # Step 3: Split at ".\n" boundaries
                parts = re.split(r'(?<=[;.])\r?\n', chunk.page_content)  # keep sentence boundaries, handle \n and \r\n
                current = ""
                for part in parts:
                    current += part + "\n"
                    if len(current) >= self.chunk_size and current.endswith((";\n",".\n")):
                        final_chunks.append(Document(page_content=current.strip(), metadata={'article': chunk.metadata["article"], 'document': self.document_name}))
                        current = ""
                if current.strip():
                    final_chunks.append(Document(page_content=current.strip(),metadata={'article': chunk.metadata["article"],'document': self.document_name}))

        for idx, chunk in enumerate(final_chunks, 1):
            chunk.metadata['id'] = f"{self.document_id}_{idx}"

        return final_chunks


# Example usage
if __name__ == "__main__":
    with open("../../documents/Про мобілізаційну підготовку та мобілізацію.txt", "r", encoding="utf-8") as f:
        text = f.read()
    chunker = ArticleSplitChunker("doc 1", "doc1", chunk_size=1000)
    chunks = chunker.split(text)
    for i, ch in enumerate(chunks, 1):
        print(f"--- ({len(ch.page_content)} symbols) {ch.metadata}---\n{ch.page_content}\n")
