import os
import json
import time
from datetime import datetime
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from langchain_core.documents import Document

from src.ai.prompts_engine import PromptsEngine
from src.embeddings.embeddings_engine import EmbeddingsEngine
from src.retreivers.retreivers_engine import RetrieverEngine


class RAGEngine:
    def __init__(self, retriever_engines: list[RetrieverEngine], prompts_engine: PromptsEngine, llm_model: str, top_k:int, meta):
        self.retriever_engines = retriever_engines
        self.prompts_engine = prompts_engine
        self.llm_model = llm_model
        self.top_k = top_k
        self.meta = meta
        if self.llm_model == "gpt-5-mini":
            self.llm = ChatOpenAI(model="gpt-5-mini", api_key=os.getenv("OPENAI_API_KEY"))
        else:
            self.llm = ChatOllama(model=llm_model)

    def find_suitable_chunks(self, query: str, log: bool = False) -> (list[Document], list[str]):
        prompts = [query]
        prompts.extend(self.prompts_engine.build_prompts(query))
        docs: list[Document] = []
        for retriever_engine in self.retriever_engines:
            for prompt in prompts:
                result = retriever_engine.retrieve(prompt, k=self.top_k)
                for res in result:
                    docs.append(res)

        top = EmbeddingsEngine.top_chunks(docs, k=self.top_k)

        if log:
            # Формуємо дані для логування
            log_entry = {
                "timestamp": datetime.utcnow().isoformat(),
                "user_query": query,
                "doc_summary": [
                    {
                        "document": d.metadata.get("document"),
                        "article": d.metadata.get("article"),
                        "score": d.metadata.get("score"),
                    }
                    for d in top
                ],
                "documents": [
                    {
                        "document": d.metadata.get("document"),
                        "article": d.metadata.get("article"),
                        "score": d.metadata.get("score"),
                        "content": d.page_content,
                    }
                    for d in top
                ],
                "prompts": [p for p in prompts],
                "prompts_model": self.prompts_engine.llm_model,
                "databases" : self.meta,
            }
            RAGEngine._write_log(log_entry, "chunks")

        return top, prompts

    def answer_query(self, query: str, start_time: float = 0.0) -> (str, list[Document]):
        if start_time == 0.0:
            start_time = time.time()

        # Отримуємо релевантні документи
        docs, prompts = self.find_suitable_chunks(query)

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

    # prompt = f"""Ви є корисним та уважним асистентом, що відповідає українською мовою.
    # Використовуйте наведений нижче контекст для формування точної та зрозумілої відповіді на запитання.
    #
    # Правила:
    # 1. Відповідайте чітко та зрозуміло, своїми словами.
    # 2. Якщо у контексті є інформація, обов'язково використайте її.
    # 3. У відповіді вказуйте посилання на відповідний документ і статтю у форматі: (Документ: <назва>, Стаття: <номер>).
    # 4. Якщо інформації у контексті недостатньо — чесно зазначте, що Ви не впевнені.
    #
    # Контекст:
    # {context}
    #
    # Питання користувача: {query}
    #
    # Ваша відповідь:"""

        prompt = f"""
Ти є корисним асистентом, який допомагає користувачам знаходити відповіді на їхні запитання, використовуючи надані текстові фрагменти як джерело інформації. 
Твоя мета — надати точну та корисну відповідь, базуючись виключно на наданій інформації.

Інструкції:

Аналіз запитання: Уважно прочитай запитання користувача та зрозумій, яку інформацію він шукає.

Пошук інформації: Використовуй надані текстові фрагменти для пошуку відповідної інформації. Кожен фрагмент містить назву документа, статтю та вміст.

Формування відповіді:

Надавай відповідь виключно на основі інформації з наданих текстових фрагментів.
Якщо інформація міститься в кількох фрагментах, об'єднай її в одну відповідь.
Вказуй назву документа та статтю, з яких взята інформація, у форматі: (Документ: [Назва документа], Стаття: [Номер статті]).
Якщо інформація відсутня в наданих фрагментах, повідом про це користувача.

Формат відповіді:

Відповідь повинна бути чіткою, лаконічною та інформативною.
Використовуй просту та зрозумілу мову.
Якщо потрібно, наведи приклади або пояснення для кращого розуміння.

Текстові фрагменти:
{context}

Запитання користувача: {query}
        """

        # Викликаємо LLM
        answer = self.llm.invoke(prompt)

        # Забезпечуємо, що відповідь – це рядок
        try:
            text = answer.content if hasattr(answer, 'content') else str(answer)
        except Exception:
            text = str(answer)

        end_time = time.time()
        elapsed_time = end_time - start_time  # in seconds
        minutes, seconds = divmod(int(elapsed_time), 60)
        print(f"Execution time: {minutes}m:{seconds}s")

        # Формуємо дані для логування
        log_entry = {
            "timestamp": datetime.utcnow().isoformat(),
            "execution_time": f"{minutes}m:{seconds}s",
            "user_query": query,
            "documents": [
                {
                    "document": d.metadata.get("document"),
                    "article": d.metadata.get("article"),
                    "score": d.metadata.get("score"),
                    "content": d.page_content,
                }
                for d in docs
            ],
            "prompts": [p for p in prompts],
            "prompts_model": self.prompts_engine.llm_model,
            "ai_request": prompt,
            "ai_answer": text,
            "prompts_engine_model": getattr(self.prompts_engine, "llm_model", None),
            "llm_model": getattr(self, "llm_model", None),
            "databases" : self.meta,
        }

        # Записуємо у JSON-файл (append mode)
        RAGEngine._write_log(log_entry, "runs")

        return text, docs

    @staticmethod
    def _write_log(log_entry, log_type):
        try:
            log_root = "log"
            os.makedirs(log_root, exist_ok=True)
            log_dir = os.path.join(log_root, log_type)
            os.makedirs(log_dir, exist_ok=True)

            # Build filename with today's date
            date_str = datetime.now().strftime("%Y-%m-%d")
            log_file = os.path.join(log_dir, f"log_{date_str}.json")

            with open(log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(log_entry, indent=4, ensure_ascii=False) + ",\n")
        except Exception as e:
            print(f"Failed to write log: {e}")