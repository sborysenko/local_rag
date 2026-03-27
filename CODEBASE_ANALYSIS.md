# Local RAG System — Codebase Analysis

> Generated: 2026-03-27
> Branch: `hybrid_embeddings`
> Last commit: `1ebbda4` — Implement hybrid embeddings

---

## Table of Contents

1. [Overview](#overview)
2. [Tech Stack](#tech-stack)
3. [Directory Structure](#directory-structure)
4. [Data Flows](#data-flows)
5. [Component Reference](#component-reference)
6. [Issues & Concerns](#issues--concerns)
7. [Recommendations](#recommendations)

---

## Overview

A **local RAG (Retrieval-Augmented Generation)** system for Ukrainian legal document retrieval. Provides a Flask web interface for uploading documents, building vector databases, and querying them with LLM-generated answers.

Key capabilities:
- Multi-database query (combine results from multiple vector DBs)
- Hybrid retrieval: dense (ChromaDB embeddings) + sparse (BM25)
- Query enhancement via LLM-generated query variants (5 per query)
- Multiple embedding backends: HuggingFace, Ollama, OpenAI, Tokenized
- Three chunking strategies optimized for Ukrainian legal documents
- Batch benchmarking tool

---

## Tech Stack

| Layer | Technology |
|---|---|
| Web framework | Flask + flask_cors |
| LLM orchestration | LangChain (Ollama, OpenAI, Community, HuggingFace) |
| Vector database | ChromaDB (persisted to disk) |
| Keyword search | BM25Okapi (rank_bm25) |
| Embeddings | sentence-transformers, Ollama, OpenAI |
| LLMs | Ollama (llama3.1, aya-23, etc.) + OpenAI gpt-5-mini |
| External services | Ollama (localhost:11434), HuggingFace Hub, OpenAI API |

---

## Directory Structure

```
local_rag/
├── app.py                    # Flask web app — all routes
├── pipeline.py               # RAG pipeline orchestration entry point
├── butch_processing.py       # Batch benchmarking script
├── requirements.txt
├── .env / .env.example
├── database/                 # Persisted vector databases
│   ├── law_hybrid_huggingface_multilingual-e5-large/
│   ├── law_hybrid_ollama_nomic-embed-text/
│   ├── law_simple_token_huggingface_multilingual-e5-large/
│   └── law_simple_token_ollama_nomic-embed-text/
├── documents/                # Source document storage
├── uploads/                  # User-uploaded files (temp)
├── log/                      # JSON execution logs
├── static/css/ static/js/    # Frontend assets
├── templates/                # Jinja2 HTML templates
│   ├── index.html            # Main query UI
│   ├── upload.html           # Document upload UI
│   ├── manage.html           # DB management UI
│   ├── prompts.html          # Chunks/prompts explorer
│   └── results.html          # Result browser (untracked, prototype)
└── src/
    ├── ai/
    │   ├── rag_engine.py         # Core RAG orchestration
    │   ├── prompts_engine.py     # Query variant generation
    │   ├── query_processor.py    # Keyword extraction (UNUSED)
    │   └── response_generator.py # Legacy LLM response (UNUSED)
    ├── chunkers/
    │   ├── chunker.py            # Abstract base class
    │   ├── chunk_engine.py       # Chunking factory/orchestrator
    │   ├── recursive_chunker.py  # LangChain recursive splitter
    │   ├── article_split_chunker.py  # Splits on "Стаття N." headers
    │   └── numbering_list_chunker.py # Splits on "1.", "1.1." sections
    ├── embeddings/
    │   ├── embeddings_engine.py      # ChromaDB wrapper + model factory
    │   ├── tokenized_embeddings.py   # Normalized embeddings (preprocessing)
    │   ├── tokenized_retreiver.py    # Standalone HybridRetriever (experimental)
    │   └── chunks_retriever.py       # Legacy retriever class (UNUSED)
    ├── retreivers/                   # NOTE: folder name typo ("retreivers")
    │   ├── retriever.py              # Abstract base class
    │   ├── retreivers_engine.py      # RetrieverEngine factory + lifecycle
    │   ├── simple_retreiver.py       # Dense-only retriever
    │   └── hybrid_retreiver.py       # Dense + BM25 retriever
    ├── database/
    │   └── document_database.py      # Legacy database class (UNUSED)
    └── utils/
        ├── metadata.py       # JSON metadata read/write helpers
        ├── file_utils.py     # File extension validation + text reading
        └── ollama_models.py  # Discovers Ollama LLM models via API
```

---

## Data Flows

### Document Upload

```
Browser (upload.html)
  └─> POST /api/upload
        ├─ Validate file extensions
        ├─ ChunkEngine.split()            [per file, chosen algorithm]
        ├─ RetrieverEngine.__init__()     [Simple or Hybrid]
        └─ RetrieverEngine.build_retriever()
              ├─ SimpleRetriever.build() / HybridRetriever.build()
              │     ├─ EmbeddingsEngine.build()   [Chroma indexing]
              │     └─ [Hybrid] BM25Okapi build + pickle to bm25.pkl
              └─ Write metadata.json
```

### Query Execution (Full RAG)

```
Browser (index.html)
  └─> POST /api/run_ai
        └─ pipeline.run_pipeline(db_names, llm_model, prompt_model, query, threshold, top_k)
              ├─ RetrieverEngine.load_retriever()   [per db_name]
              ├─ PromptsEngine.__init__(prompt_model)
              ├─ RAGEngine.__init__(retrievers, prompts_engine, llm_model, top_k, meta)
              └─ RAGEngine.answer_query(query, start_time)
                    ├─ find_suitable_chunks(query)
                    │     ├─ PromptsEngine.build_prompts(query)  [5 variants via LLM]
                    │     ├─ RetrieverEngine.retrieve()          [per variant + original]
                    │     ├─ Deduplicate by score
                    │     ├─ EmbeddingsEngine.top_chunks()       [rank + take top_k]
                    │     └─ _write_log()                        [chunks log]
                    ├─ Format context (document name + article citations)
                    ├─ LLM.invoke(prompt + context)
                    ├─ _write_log()                              [answer log]
                    └─ Return (answer_text, docs)
```

### Hybrid Retrieval (within HybridRetriever.retrieve)

```
query
  ├─ Dense path:  EmbeddingsEngine.find_chunks(all docs, no threshold)
  │                  → scores[i] = 1/(1+distance)
  ├─ BM25 path:   clean_query(query) → BM25Okapi.get_scores()
  ├─ Normalize both score arrays independently to [0,1]
  ├─ combined[i] = alpha * bm25_norm[i] + (1-alpha) * dense_norm[i]
  └─ sort desc → take top_k → filter by threshold → return Documents
```

---

## Component Reference

### app.py — Flask Routes

| Method | Route | Purpose |
|---|---|---|
| GET | `/` | Main query UI |
| GET | `/upload` | Document upload UI |
| GET | `/manage` | DB management UI |
| GET | `/prompts` | Chunks/prompts explorer |
| GET | `/api/dbs_list` | List DBs with metadata |
| GET | `/api/vector_dbs` | List DBs with full metadata |
| GET | `/api/models?engine=` | Embedding models for engine |
| GET | `/api/chunking_models` | Prompt generation models |
| GET | `/api/llm_models` | Available LLM models (Ollama) |
| GET | `/api/chunkers` | Available chunking algorithms |
| POST | `/api/find_prompts` | Generate 5 query variants |
| POST | `/api/find_chunks` | Retrieve relevant chunks |
| POST | `/api/preview_chunks` | Preview chunking before upload |
| POST | `/api/upload` | Upload files + build vector DB |
| POST | `/api/run_ai` | Full RAG pipeline execution |
| DELETE | `/api/remove_db/<name>` | Delete a vector DB |

**Config constants**:
```python
DATABASE_ROOT = os.path.join(os.path.dirname(__file__), "database")
UPLOAD_ROOT   = os.path.join(os.path.dirname(__file__), "uploads")
ALLOWED_EXTENSIONS = {"txt", "md", "pdf"}
DEFAULT_TOP_K = 5
```

---

### pipeline.py

```python
run_pipeline(
    db_names: list[str],
    llm_model: str,
    prompt_model: str,
    query: str,
    threshold: float,
    top_k: int
) -> tuple[str, str]   # (answer_text, top_documents_str)
```

Loads RetrieverEngines, creates PromptsEngine + RAGEngine, calls `answer_query()`.

---

### src/ai/rag_engine.py — RAGEngine

```python
RAGEngine(
    retriever_engines: list[RetrieverEngine],
    prompts_engine: PromptsEngine,
    llm_model: str,        # Ollama model name or "gpt-5-mini"
    top_k: int,
    meta: dict
)
```

| Method | Description |
|---|---|
| `find_suitable_chunks(query, log=False)` | Retrieve + deduplicate + rank chunks across all retrievers and all query variants |
| `answer_query(query, start_time)` | Full RAG: chunks → context → LLM → log → return (answer, docs) |
| `_write_log(log_entry, log_type)` | Append JSON entry to `log/<type>/log_YYYY-MM-DD.json` |

**LLM detection**: `"gpt-5-mini"` → ChatOpenAI; otherwise → ChatOllama.

---

### src/ai/prompts_engine.py — PromptsEngine

```python
PromptsEngine(llm_model: str)
build_prompts(query: str) -> list[str]    # 5 semantic query variants
get_models() -> list[str]                 # static, hardcoded list
```

Supported models: `llama3.1:latest`, `Llama-3.1-Tulu-3-8B-GGUF:Q4_K_M`, `aya-23-8B-GGUF:Q4_K_M`, `gpt-5-mini`, `NoModel`.

---

### src/chunkers/ — Chunking Strategies

**ChunkEngine** (factory):
```python
ChunkEngine(document_name, document_id, algorithm, chunk_size=1000, chunk_overlap=100)
split(text: str) -> list[Document]
get_chunkers() -> ["Recursive", "Article split", "Numbering split"]
```

| Algorithm | Class | Logic |
|---|---|---|
| `Recursive` | `RecursiveChunker` | LangChain `RecursiveCharacterTextSplitter` with separators `["\n\n", "\n", " ", ""]` |
| `Article split` | `ArticleSplitChunker` | Regex split on `Стаття\s+\d+\.`; sub-splits long articles at `[;.]\n` |
| `Numbering split` | `NumberingListChunker` | Regex split on `(\d+\.)+\s`; word-boundary sub-splits; ignores `№ N` references |

**Metadata per chunk**:
- Recursive: `{document: str, id: str}`
- Article/Numbering: `{article: int|str, document: str, id: str}`

---

### src/embeddings/embeddings_engine.py — EmbeddingsEngine

```python
EmbeddingsEngine(db_path, engine, model_name, threshold=0.5)
build(docs: list[Document])
find_chunks(query, k=5, use_threshold=True) -> list[Document]
top_chunks(chunks, k=5) -> list[Document]           # static
sort_chunks(chunks) -> list[Document]               # static, sort by score desc
get_document(id) / get_documents(ids)
get_documents_metadata() -> list[dict]
get_huggingface_models() / get_ollama_models()      # static, from .env
```

Score conversion: `score = 1.0 / (1.0 + distance)` (Euclidean → similarity).

Supported engines: `HuggingFaceEmbeddings`, `OllamaEmbeddings`, `OpenAIEmbeddings`, `TokenizedEmbeddings`.

---

### src/embeddings/tokenized_embeddings.py — TokenizedEmbeddings

Wraps any embeddings backend with text normalization:
- Lowercase
- Remove non-word chars → space (`r"[^\w\s]"`)
- Collapse whitespace

---

### src/retreivers/ — Retriever Implementations

**SimpleRetriever** — delegates directly to `EmbeddingsEngine.find_chunks()`.

**HybridRetriever** — BM25 + dense fusion:
```python
HybridRetriever(embeddings_engine, embeddings_model, database_path, alpha=0.5, threshold=0.5)
build(documents)    # Chroma + BM25Okapi + bm25.pkl pickle
load()              # Load Chroma metadata + unpickle BM25
retrieve(query, k)  # Dense + BM25 → normalize → combine → rank → filter
```

**RetrieverEngine** — factory + lifecycle manager:
```python
RetrieverEngine(retriever_type, embeddings_engine, embeddings_model,
                database_root, database_name, alpha=0.5, threshold=0.5)
build_retriever(documents, documents_metadata) -> self
retrieve(query, k=5) -> list[Document]
load_retriever(database_root, database_name, threshold)  # classmethod
```

Persists `metadata.json` with: `retriever_type`, `embeddings_engine`, `embeddings_model`, `alpha`, `documents[]`.

---

### src/utils/

| File | Function | Description |
|---|---|---|
| `metadata.py` | `metadata_path(db_path)` | `<db_path>/metadata.json` |
| | `write_metadata(db_path, meta)` | Write JSON with UTF-8 |
| | `read_metadata(db_path)` | Read JSON; returns `None` on error |
| `file_utils.py` | `allowed_file(filename)` | Check extension in `{txt, md, pdf}` |
| | `read_text_from_file(path)` | UTF-8 read with `errors="ignore"` |
| `ollama_models.py` | `get_ollama_llm_models()` | GET `localhost:11434/api/tags`, filter out embedding models |

---

### Pre-built Databases

| Database | Retriever | Engine | Model |
|---|---|---|---|
| `law_hybrid_huggingface_multilingual-e5-large` | Hybrid | HuggingFace | multilingual-e5-large |
| `law_hybrid_ollama_nomic-embed-text` | Hybrid | Ollama | nomic-embed-text |
| `law_simple_token_huggingface_multilingual-e5-large` | Simple | HuggingFace | multilingual-e5-large |
| `law_simple_token_ollama_nomic-embed-text` | Simple | Ollama | nomic-embed-text |

---

## Issues & Concerns

### Critical

| # | Issue | Location |
|---|---|---|
| C1 | **Invalid JSON logs** — entries appended with trailing commas, files are not valid JSON | `rag_engine.py: _write_log()` |
| C2 | **No error handling** — LLM calls, DB loads, Ollama API have no try/except | All AI components |
| C3 | **Hardcoded Ollama endpoint** — `localhost:11434` not configurable via env | `ollama_models.py`, `hybrid_retreiver.py` |
| C4 | **No authentication** — all API endpoints publicly accessible | `app.py` |

### High

| # | Issue | Location |
|---|---|---|
| H1 | **Fragile LLM JSON parsing** — PromptsEngine silently returns `[]` on bad LLM output | `prompts_engine.py: _parse_json()` |
| H2 | **Debug `print` in production** — `_parse_json()` prints debug output | `prompts_engine.py` |
| H3 | **Inefficient retrieval** — HybridRetriever rebuilds ID map on every `retrieve()` call | `hybrid_retreiver.py` |
| H4 | **Silent failures** — `read_metadata()`, `get_ollama_llm_models()` swallow all exceptions | `metadata.py`, `ollama_models.py` |
| H5 | **Threshold after top-k** — HybridRetriever filters by threshold AFTER ranking, can return 0 results | `hybrid_retreiver.py: retrieve()` |

### Medium

| # | Issue | Location |
|---|---|---|
| M1 | **Distance conversion assumption** — `1/(1+distance)` assumes Euclidean; breaks for cosine distances | `embeddings_engine.py` |
| M2 | **Unused code** — `ResponseGenerator`, `QueryProcessor`, `DocumentDatabase`, `chunks_retriever.py` | Multiple files |
| M3 | **Duplicated UKR_STOPWORDS** — defined independently in two files | `hybrid_retreiver.py`, `tokenized_retreiver.py` |
| M4 | **No input validation** — threshold, top_k, chunk_size not range-checked in API | `app.py` |
| M5 | **results.html untracked** — unfinished template with hardcoded sample data | `templates/results.html` |

### Low

| # | Issue | Location |
|---|---|---|
| L1 | **Typo in folder name** — `retreivers/` should be `retrievers/` | `src/retreivers/` |
| L2 | **Typo in file name** — `butch_processing.py` should be `batch_processing.py` | root |
| L3 | **Hardcoded model list** — `PromptsEngine.get_models()` returns static list | `prompts_engine.py` |
| L4 | **`errors="ignore"` on file read** — silently drops non-UTF-8 content | `file_utils.py` |
| L5 | **Duplicate stopwords** in two experimental files | `tokenized_retreiver.py`, `hybrid_retreiver.py` |

---

## Recommendations

1. **Fix log format** — write proper JSON arrays or JSONL format in `_write_log()`
2. **Add `try/except`** around all LLM calls, Chroma operations, and Ollama HTTP calls
3. **Externalize Ollama URL** — read from `.env` (e.g. `OLLAMA_BASE_URL=http://localhost:11434`)
4. **Retry + fallback** in `PromptsEngine.build_prompts()` — retry on parse failure, fall back to original query
5. **Remove debug print** from `prompts_engine.py`
6. **Cache ID map** in HybridRetriever (build once in `load()`/`build()`, not on every `retrieve()`)
7. **Move threshold filter before top-k** — or apply as soft penalty, not hard filter
8. **Consolidate stopwords** into `src/utils/ukrainian_stopwords.py`
9. **Delete dead code** — `QueryProcessor`, `ResponseGenerator`, `DocumentDatabase`, `chunks_retriever.py`
10. **Add input validation** to all POST endpoints (validate types and ranges)
11. **Fix `results.html`** or remove from codebase
12. **Rename typos** — `retreivers/` → `retrievers/`, `butch_processing.py` → `batch_processing.py`
