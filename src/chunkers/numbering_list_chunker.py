import re
from langchain_core.documents import Document

from src.chunkers.chunker import Chunker


class NumberingListChunker(Chunker):
    def __init__(self, document_name:str, chunk_size: int = 800):
        self.document_name = document_name
        self.chunk_size = chunk_size

    # def split(self, text: str) -> list[Document]:
    #     documents: list[Document] = []
    #
    #     # Match items like "41. some text"
    #     pattern = r"(\d+)\.\s"
    #     parts = re.split(pattern, text)
    #
    #     # parts looks like ['', num1, text1, num2, text2, ...]
    #     for i in range(1, len(parts), 2):
    #         article_num = parts[i]
    #         article_text = parts[i + 1].strip()
    #
    #         if not article_text:
    #             continue
    #
    #         # Prepend the number back to the text
    #         full_item_text = f"{article_num}. {article_text}"
    #
    #         # Split into paragraphs (double newlines preferred)
    #         paragraphs = re.split(r"\n", article_text)
    #
    #         current_chunk = ""
    #         first_chunk = True
    #
    #         for para in paragraphs:
    #             para = para.strip()
    #             if not para:
    #                 continue
    #
    #             # If a paragraph itself is too large → split into slices
    #             if len(para) > self.chunk_size:
    #                 # flush current_chunk first
    #                 if current_chunk:
    #                     documents.append(
    #                         Document(
    #                             page_content=(f"{article_num}. {current_chunk}" if first_chunk else current_chunk),
    #                             metadata={"document": self.document_name, "article": article_num},
    #                         )
    #                     )
    #                     current_chunk = ""
    #                     first_chunk = False
    #
    #                 for j in range(0, len(para), self.chunk_size):
    #                     chunk_text = para[j:j + self.chunk_size]
    #                     documents.append(
    #                         Document(
    #                             page_content=(f"{article_num}. {chunk_text}" if first_chunk else chunk_text),
    #                             metadata={"document": self.document_name, "article": article_num},
    #                         )
    #                     )
    #                     first_chunk = False
    #             else:
    #                 if len(current_chunk) + len(para) + 1 <= self.chunk_size:
    #                     current_chunk += ("\n" if current_chunk else "") + para
    #                 else:
    #                     # flush current_chunk
    #                     if current_chunk:
    #                         documents.append(
    #                             Document(
    #                                 page_content=(f"{article_num}. {current_chunk}" if first_chunk else current_chunk),
    #                                 metadata={"document": self.document_name, "article": article_num},
    #                             )
    #                         )
    #                         first_chunk = False
    #                     current_chunk = para
    #
    #         # flush leftovers
    #         if current_chunk:
    #             documents.append(
    #                 Document(
    #                     page_content=(f"{article_num}. {current_chunk}" if first_chunk else current_chunk),
    #                     metadata={"document": self.document_name, "article": article_num},
    #                 )
    #             )
    #
    #     return documents

    def _word_chunks(self, text: str, limit: int) -> list[str]:
        """
        Split `text` into chunks of length <= limit without breaking words.
        If a single word is longer than `limit`, it is emitted as a single (overlong) chunk.
        """
        chunks: list[str] = []
        current = ""

        # tokens are 'word + following spaces' so we keep original spacing within a chunk
        for m in re.finditer(r"\S+\s*", text):
            token = m.group(0)

            if not current:
                # start a new chunk
                if len(token) <= limit:
                    current = token
                else:
                    # one very long word: emit as is (unsplit)
                    chunks.append(token.strip())
            else:
                if len(current) + len(token) <= limit:
                    current += token
                else:
                    # flush current, then decide how to place token
                    chunks.append(current.rstrip())
                    if len(token) <= limit:
                        current = token
                    else:
                        # very long single word: emit as its own chunk
                        chunks.append(token.strip())
                        current = ""

        if current:
            chunks.append(current.rstrip())

        return chunks


    def split(self, text: str) -> list[Document]:
        documents: list[Document] = []

        # Match items like "41. some text"
        pattern = r"(\d+)\.\s"
        parts = re.split(pattern, text)

        # parts looks like ['', num1, text1, num2, text2, ...]
        for i in range(1, len(parts), 2):
            article_num = parts[i]
            article_text = parts[i + 1].strip()

            if not article_text:
                continue

            # Split into paragraphs (line breaks)
            paragraphs = re.split(r"\n", article_text)

            current_chunk = ""
            first_chunk = True

            for para in paragraphs:
                para = para.strip()
                if not para:
                    continue

                # If a paragraph itself is too large → split by WORDS, not characters
                if len(para) > self.chunk_size:
                    # flush current_chunk first
                    if current_chunk:
                        documents.append(
                            Document(
                                page_content=(f"{article_num}. {current_chunk}" if first_chunk else current_chunk),
                                metadata={"document": self.document_name, "article": article_num},
                            )
                        )
                        current_chunk = ""
                        first_chunk = False

                    # chunk the long paragraph on word boundaries
                    for chunk_text in self._word_chunks(para, self.chunk_size):
                        documents.append(
                            Document(
                                page_content=(f"{article_num}. {chunk_text}" if first_chunk else chunk_text),
                                metadata={"document": self.document_name, "article": article_num},
                            )
                        )
                        first_chunk = False
                else:
                    # Try to append the whole paragraph to the current chunk
                    sep = ("\n" if current_chunk else "")
                    if len(current_chunk) + len(sep) + len(para) <= self.chunk_size:
                        current_chunk += sep + para
                    else:
                        # flush current_chunk
                        if current_chunk:
                            documents.append(
                                Document(
                                    page_content=(f"{article_num}. {current_chunk}" if first_chunk else current_chunk),
                                    metadata={"document": self.document_name, "article": article_num},
                                )
                            )
                            first_chunk = False
                        current_chunk = para

            # flush leftovers
            if current_chunk:
                documents.append(
                    Document(
                        page_content=(f"{article_num}. {current_chunk}" if first_chunk else current_chunk),
                        metadata={"document": self.document_name, "article": article_num},
                    )
                )

        return documents