import os
import time

from src.ai.prompts_engine import PromptsEngine
from src.ai.rag_engine import RAGEngine
from src.retreivers.retreivers_engine import RetrieverEngine

DATABASE_ROOT = os.path.join(os.path.dirname(__file__), "database")

def run_pipeline(db_names: list[str], llm_model: str, prompt_model: str, query: str, threshold: float, top_k: int) -> tuple[str, str]:
    start_time = time.time()
    retriever_engines = []
    metas = []

    for db_name in db_names:
        retriever_engine = RetrieverEngine.load_retriever(DATABASE_ROOT, db_name, threshold)
        retriever_engines.append(retriever_engine)
        metas.append(retriever_engine.meta)

    prompts_engine = PromptsEngine(prompt_model)
    rag_engine = RAGEngine(retriever_engines, prompts_engine, llm_model, top_k, meta=metas)
    answer, top = rag_engine.answer_query(query=query, start_time=start_time)
    return answer, top
