import requests
from src.embeddings.embeddings_engine import EmbeddingsEngine


def get_ollama_llm_models()-> list[str]:
    response = requests.get("http://localhost:11434/api/tags")
    models = response.json()["models"]

    model_names = []
    for model in models:
        model_name = model["name"]
        if model_name not in EmbeddingsEngine.get_ollama_models():
            model_names.append(model_name)
    return model_names
