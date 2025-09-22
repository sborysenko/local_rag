from langchain_ollama import ChatOllama

# =========================
# 4. Клас генерації відповіді
# =========================
class ResponseGenerator:
    def __init__(self, model="hf.co/bartowski/Llama-3.1-Tulu-3-8B-GGUF:Q4_K_M"):
        self.llm = ChatOllama(model=model, temperature=0)

    def generate(self, query: str, retrievers: list, top_k=5) -> str:
        # Отримати уривки з кожного retriever
        all_chunks = []
        for r in retrievers:
            all_chunks.extend(r.retrieve(query, top_k=top_k))

        # Вибрати глобальний топ-K
        all_chunks = list(dict.fromkeys(all_chunks))  # унікалізація
        all_chunks = all_chunks[:top_k]

        context_text = "\n\n".join(all_chunks)

        prompt = f"""
Ви — юридичний експерт Міністерства оборони України. 
Ваше завдання: підготувати офіційну письмову відповідь на звернення громадянина, 
посилаючись на надані уривки з законодавства.

Питання користувача:
---
{query}
---

Найрелевантніші уривки з нормативних актів:
---
{context_text}
---

Сформуйте відповідь у стилі офіційного листа (звернення + інформування + цитування статей + підсумок).
Не вигадуйте норм, яких немає в контексті.
"""
        response = self.llm.invoke(prompt)
        return response.content if hasattr(response, "content") else str(response)
