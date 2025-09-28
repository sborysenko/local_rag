import json
import os

from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain

class PromptsEngine:
    def __init__(self, llm_model: str):
        self.llm_model = llm_model
        if self.llm_model == "NoModel":
            self.llm = None
        elif self.llm_model == "gpt-5-mini":
            self.llm = ChatOpenAI(model="gpt-5-mini", api_key=os.getenv("OPENAI_API_KEY"))
        else:
            self.llm = ChatOllama(model=llm_model)

    @staticmethod
    def get_models() -> list[str]:
        return ["llama3.1:latest", "hf.co/bartowski/Llama-3.1-Tulu-3-8B-GGUF:Q4_K_M", "hf.co/bartowski/aya-23-8B-GGUF:Q4_K_M", "gpt-5-mini"]

    def build_prompts(self, query: str) -> list[str]:
        if not self.llm:
            return []

        template = """
        Тобі дано оригінальний пошуковий запит користувача:
        "{query}"

        Згенеруй рівно 5 різних варіантів цього запиту для пошуку у тексті.
        Варіанти мають бути семантично близькі, але сформульовані по-різному.

        Видай відповідь ТІЛЬКИ у форматі JSON-масиву, де кожен елемент має вигляд:
        [{{"query": "<query variant>"}}]

        Фінальний формат:
        [{{ "query": "..." }},{{ "query": "..." }},{{ "query": "..." }},{{ "query": "..." }},{{ "query": "..." }}]
        """
        prompt = PromptTemplate(template=template, input_variables=["query"])

        chain = prompt | self.llm

        response = chain.invoke({"query": query})

        return self._parse_json(response.content)

    def _parse_json(self, json_str: str) -> list[str]:
        try:
            data = json.loads(json_str)
            print(data)
            return [item["query"] for item in data if "query" in item]
        except (json.JSONDecodeError, TypeError):
            return []
