# =========================
# 3. Клас пошуку уривків
# =========================
from src.ai.query_processor import QueryProcessor
from src.database.document_database import DocumentDatabase
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np


class Retriever:
    def __init__(self, db: DocumentDatabase, qp: QueryProcessor):
        self.db = db
        self.qp = qp
        self.embeddings_model = db.embeddings_model

    def retrieve(self, query: str, top_k=5) -> list:
        keywords = self.qp.extract_keywords(query)

        # BM25
        scores_bm25 = self.db.bm25.get_scores(keywords)

        # Embedding similarity
        query_emb = self.embeddings_model.embed_query(query)
        scores_emb = cosine_similarity([query_emb], self.db.embeddings)[0]

        # Гібридна оцінка
        final_scores = 0.5 * scores_bm25 + 0.5 * scores_emb

        top_idx = np.argsort(final_scores)[::-1][:top_k]
        return [self.db.docs[i] for i in top_idx]
