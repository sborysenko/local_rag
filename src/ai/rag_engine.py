import os
import json
from datetime import datetime
from langchain_community.chat_models import ChatOllama
from langchain_openai import ChatOpenAI
from langchain_core.documents import Document

from src.ai.prompts_engine import PromptsEngine
from src.embeddings.embeddings_engine import EmbeddingsEngine


class RAGEngine:
    def __init__(self, embeddings_engine: EmbeddingsEngine, prompts_engine: PromptsEngine, llm_model: str = "llama3", top_k:int = 5):
        self.embeddings_engine = embeddings_engine
        self.prompts_engine = prompts_engine
        self.llm_model = llm_model
        self.top_k = top_k
        if self.llm_model == "gpt-5-mini":
            self.llm = ChatOpenAI(model="gpt-5-mini", api_key=os.getenv("OPENAI_API_KEY"))
        else:
            self.llm = ChatOllama(model=llm_model)

    def find_sutable_chunks(self, query: str) -> (list[Document], list[str]):
        prompts = self.prompts_engine.build_prompts(query)
        docs = []
        docs.extend(self.embeddings_engine.find_chunks(query, k=self.top_k))
        for prompt in prompts:
            docs.extend(self.embeddings_engine.find_chunks(prompt, k=self.top_k))
        top = EmbeddingsEngine.top_chunks(docs, k=self.top_k)
        return top, prompts

    def answer_query(self, query: str) -> (str, list[Document]):
        # Отримуємо релевантні документи
        docs, prompts = self.find_sutable_chunks(query)

        # Формуємо контекст з цитатами
        context_parts = []
        for d in docs:
            doc_name = d.metadata.get("document", "Невідомий документ")
            article = d.metadata.get("article", "Невідома стаття")
            context_parts.append(
                f"Документ: {doc_name}, Стаття: {article}\n{d.page_content}"
            )

        context = "\n\n".join(context_parts)

        # Покращена підказка українською для підвищення якості відповіді
        prompt = f"""Ви є корисним та уважним асистентом, що відповідає українською мовою. 
    Використовуйте наведений нижче контекст для формування точної та зрозумілої відповіді на запитання.
    
    Правила:
    1. Відповідайте чітко та зрозуміло, своїми словами.
    2. Якщо у контексті є інформація, обов'язково використайте її.
    3. У відповіді вказуйте посилання на відповідний документ і статтю у форматі: (Документ: <назва>, Стаття: <номер>).
    4. Якщо інформації у контексті недостатньо — чесно зазначте, що Ви не впевнені.
    
    Контекст:
    {context}
    
    Питання користувача: {query}
    
    Ваша відповідь:"""

        # Викликаємо LLM
        answer = self.llm.invoke(prompt)

        # Забезпечуємо, що відповідь – це рядок
        try:
            text = answer.content if hasattr(answer, 'content') else str(answer)
        except Exception:
            text = str(answer)

        # Формуємо дані для логування
        log_entry = {
            "timestamp": datetime.utcnow().isoformat(),
            "user_query": query,
            "documents": [
                {
                    "document": d.metadata.get("document"),
                    "article": d.metadata.get("article"),
                    "content": d.page_content,
                }
                for d in docs
            ],
            "prompts": [p for p in prompts],
            "ai_request": prompt,
            "ai_answer": text,
            "prompts_engine_model": getattr(self.prompts_engine, "llm_model", None),
            "llm_model": getattr(self, "llm_model", None),
        }

        # Записуємо у JSON-файл (append mode)
        with open("log/ai_calls_log.json", "a", encoding="utf-8") as f:
            f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")

        return text, docs

#     def answer_query(self, query: str) -> (str, list[Document]):
#         docs = self.find_sutable_chunks(query)
#
#         context = "\n\n".join([d.page_content for d in docs])
#         prompt = f"""You are a helpful assistant. Use the following context to answer the question.
# If the answer cannot be found in the context, say you are not sure.
#
# Context:
# {context}
#
# Question: {query}
#
# Answer:"""
#         answer = self.llm.invoke(prompt)
#         # ensure answer is plain string
#         try:
#             text = answer.content if hasattr(answer, 'content') else str(answer)
#         except Exception:
#             text = str(answer)
#         return text, docs
