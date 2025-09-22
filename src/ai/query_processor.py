# =========================
# 2. Клас обробки запиту
# =========================
class QueryProcessor:
    def extract_keywords(self, query: str) -> list:
        tokens = self._clean_query(query)
        keywords = tokens.copy()

        q = query.lower()
        if "сумісницт" in q or "сумісник" in q:
            keywords += ["місце роботи", "за місцем роботи", "сумісник"]
        if "облік" in q or "військов" in q:
            keywords += ["військовий облік", "військовозобов'язані", "резервісти"]

        return list(dict.fromkeys(keywords))

    def _clean_query(self, text: str) -> list:
        stopwords = {"та", "і", "або", "в", "на", "до", "з", "про", "за"}
        tokens = text.lower().split()
        return [t for t in tokens if t not in stopwords]