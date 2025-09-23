import re
from langchain_core.documents import Document

from src.chunkers.chunker import Chunker

class NumberingListChunker(Chunker):
    def __init__(self, document_name:str, document_id: str, chunk_size: int = 800):
        self.document_name = document_name
        self.document_id = document_id
        self.chunk_size = chunk_size

    @staticmethod
    def _word_chunks(text: str, limit: int) -> list[str]:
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

    def _should_ignore_numbering(self, text: str, match_start: int, lookback: int = 50) -> bool:
        """
        Return True if this numbering match should be ignored because it is part of a '№' construct.
        We look back up to `lookback` characters and if we find the last '№' and the text between that '№'
        and the numbering contains only whitespace/digits, we treat the numbering as part of the №-number
        and therefore DO NOT split there.
        """
        start = max(0, match_start - lookback)
        prev_slice = text[start:match_start]
        last_num_sign = prev_slice.rfind("№")
        if last_num_sign == -1:
            return False

        # Text between '№' and the numbering match start
        between = prev_slice[last_num_sign + 1 :]
        # If between contains only whitespace and digits, it's likely part of the same numeric token (e.g. "№ 6\n06.")
        if re.fullmatch(r"[\s\d]*", between):
            return True
        return False

    def split(self, text: str) -> list[Document]:
        documents: list[Document] = []

        # Candidate pattern: numbering groups that END with a dot, e.g. "1.", "1.1.", "2.3.4."
        numbering_pattern = re.compile(r"((?:\d+\.)+)\s")

        # Collect matches that are NOT part of a '№' expression
        matches = []
        for m in numbering_pattern.finditer(text):
            if not self._should_ignore_numbering(text, m.start()):
                matches.append(m)

        # If no valid matches found, return empty list (same behaviour as original implementation)
        if not matches:
            return documents

        # Build sections: each match's content runs until the next match's start (or end of text)
        for idx, m in enumerate(matches):
            article_num_raw = m.group(1)  # contains trailing dots e.g. "1.1."
            article_num = article_num_raw.rstrip(".")  # store clean number without trailing dot
            content_start = m.end()
            content_end = matches[idx + 1].start() if (idx + 1) < len(matches) else len(text)
            article_text = text[content_start:content_end].strip()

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

        for idx, document in enumerate(documents, 1):
            document.metadata['id'] = f"{self.document_id}_{idx}"

        return documents
