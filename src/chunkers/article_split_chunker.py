import re

from langchain_core.documents import Document

from src.chunkers.chunker import Chunker


class ArticleSplitChunker(Chunker):
    def __init__(self, document_name:str):
        self.document_name = document_name

    def split(self, text: str, max_len:int = 1000) -> list[Document]:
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
            if len(chunk.page_content) <= max_len:
                final_chunks.append(chunk)
            else:
                # Step 3: Split at ".\n" boundaries
                parts = re.split(r'(?<=[;.])\n', chunk.page_content)  # keep sentence boundaries
                current = ""
                for part in parts:
                    current += part + "\n"
                    if len(current) >= max_len and current.endswith((";\n",".\n")):
                        final_chunks.append(Document(page_content=current.strip(), metadata={'article': chunk.metadata["article"], 'document': self.document_name}))
                        current = ""
                if current.strip():
                    final_chunks.append(Document(page_content=current.strip(),metadata={'article': chunk.metadata["article"],'document': self.document_name}))

        return final_chunks


# Example usage
if __name__ == "__main__":
    with open("../../documents/Про мобілізаційну підготовку та мобілізацію.txt", "r", encoding="utf-8") as f:
        text = f.read()
    chunker = ArticleSplitChunker("doc 1")
    chunks = chunker.split(text, max_len=1000)
    for i, ch in enumerate(chunks, 1):
        print(f"--- ({len(ch.page_content)} symbols) {ch.metadata}---\n{ch.page_content}\n")
