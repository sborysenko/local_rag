import time

import requests
from dotenv import load_dotenv

from pipeline import run_pipeline

# REST API endpoint URL
url = "http://localhost:5000/api/run_ai"

# Optional headers
headers = {
    "Content-Type": "application/json",
}

QUERIES = ["Щодо військового обліку працівників, які працюють на умовах сумісництва",
           "Щодо необхідності проходити медичний огляд ВЛК чоловікам (25 – 60 років), які були визнані непридатними до військової служби із виключенням з військового обліку до 2022 року"]

DATABASES = ["law_hybrid_huggingface_multilingual-e5-large",
             "law_hybrid_ollama_nomic-embed-text",
             "law_simple_token_huggingface_multilingual-e5-large",
             "law_simple_token_ollama_nomic-embed-text"]
PROMPT_MODELS = ["NoModel",
                 "hf.co/xtuner/llava-llama-3-8b-v1_1-gguf:F16",
                 "gpt-oss:20b",
                 "gemma3:27b",
                 "aya-expanse:latest",
                 "mannix/llamax3-8b-alpaca:latest",
                 "hf.co/dphn/dolphin-2.9.3-mistral-nemo-12b-gguf:Q4_K_M",
                 "hf.co/bartowski/Llama-3.1-Tulu-3-8B-GGUF:Q4_K_M",
                 "hf.co/bartowski/aya-23-8B-GGUF:Q4_K_M",
                 "hf.co/bartowski/Ministral-8B-Instruct-2410-GGUF:Q4_K_M",
                 "gpt-5-mini"]
LLM_MODELS =   ["hf.co/xtuner/llava-llama-3-8b-v1_1-gguf:F16",
                "gpt-oss:20b",
                "gemma3:27b",
                "aya-expanse:latest",
                "mannix/llamax3-8b-alpaca:latest",
                "hf.co/dphn/dolphin-2.9.3-mistral-nemo-12b-gguf:Q4_K_M",
                "hf.co/bartowski/Llama-3.1-Tulu-3-8B-GGUF:Q4_K_M",
                "hf.co/bartowski/aya-23-8B-GGUF:Q4_K_M",
                "hf.co/bartowski/Ministral-8B-Instruct-2410-GGUF:Q4_K_M",
                "gpt-5-mini"]

def call_api(db_name: str, query: str, prompt_model: str, llm_model: str, top_k: int, threshold: float) -> None:
    payload = {
        "dbNames": [db_name],
        "query": query,
        "promptModel": prompt_model,
        "llmModel": llm_model,
        "topK": top_k,
        "threshold": threshold}
    requests.post(url, headers=headers, json=payload)

class Parameters:
    def __init__(self, db_name: str, query: str, prompt_model: str, llm_model: str, top_k: int, threshold: float):
        self.db_name = db_name
        self.query = query
        self.prompt_model = prompt_model
        self.llm_model = llm_model
        self.top_k = top_k
        self.threshold = threshold

if __name__ == "__main__":
    load_dotenv()

    parameters_list: list[Parameters] = []

    for query in QUERIES:
        for db_name in DATABASES:
            for prompt_model in PROMPT_MODELS:
                for llm_model in LLM_MODELS:
                    parameters_list.append(Parameters(db_name, query, prompt_model, llm_model, 5, 0.5))

    skip = 1033
    count = 1
    for parameters in parameters_list:
        for i in range(3):
            start_time = time.time()
            start_time_ns = time.time_ns()
            # print(f"Calling API [{count}] for: DB={parameters.db_name}, PromptModel={parameters.prompt_model}, LLMModel={parameters.llm_model}")
            if count <= skip:
                print(f"Skipping {count} of {len(parameters_list)*3}")
                count += 1
                continue
            run_pipeline([parameters.db_name], parameters.llm_model, parameters.prompt_model, parameters.query, parameters.threshold, parameters.top_k)
            end_time = time.time()
            end_time_ns = time.time_ns()
            elapsed_time = end_time - start_time  # in seconds
            elapsed_time_ns = (end_time_ns - start_time_ns)/10000 # in seconds
            minutes, seconds = divmod(int(elapsed_time), 60)
            print(f"✅ API call successful [{count}] in [{minutes}m:{seconds}s ({elapsed_time_ns}s)] for: DB={parameters.db_name}, Query='{parameters.query[:30]}...', PromptModel={parameters.prompt_model}, LLMModel={parameters.llm_model}")
            count += 1
