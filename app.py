import os
import json

from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import shutil

from src.ai.prompts_engine import PromptsEngine
from src.chunkers.chunk_engine import ChunkEngine
from src.embeddings.embeddings_engine import EmbeddingsEngine
from src.retreivers.retreivers_engine import RetrieverEngine
from src.utils.file_utils import allowed_file, read_text_from_file
from src.utils.metadata import write_metadata, read_metadata
from src.ai.rag_engine import RAGEngine
from src.utils.ollama_models import get_ollama_llm_models

# ---------------- Config ----------------
DATABASE_ROOT = os.path.join(os.path.dirname(__file__), "database")
UPLOAD_ROOT = os.path.join(os.path.dirname(__file__), "uploads")
os.makedirs(DATABASE_ROOT, exist_ok=True)
os.makedirs(UPLOAD_ROOT, exist_ok=True)

ALLOWED_EXTENSIONS = { "txt", "md", "pdf" }  # pdf ingestion will treat as text if extractable
DEFAULT_TOP_K = 5

app = Flask(__name__)
CORS(app)

# ---------------- Helpers ----------------
def dbs_list():
    items = []
    if not os.path.isdir(DATABASE_ROOT):
        return items
    for name in os.listdir(DATABASE_ROOT):
        path = os.path.join(DATABASE_ROOT, name)
        if os.path.isdir(path):
            meta = read_metadata(path)
            items.append({ "name": name, "meta": meta })
    items.sort(key=lambda x: x["name"].lower())
    return items

# ---------------- Routes: UI ----------------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/upload")
def upload_page():
    return render_template("upload.html")

@app.route("/manage")
def manage_page():
    return render_template("manage.html")

@app.route("/prompts")
def prompts():
    return render_template("prompts.html")

@app.route("/api/remove_db/<db_name>", methods=["DELETE"])
def remove_db(db_name):
    db_path = os.path.join("database", db_name)
    meta_path = os.path.join(db_path, "metadata.json")
    if os.path.exists(db_path):
        shutil.rmtree(db_path)
        return jsonify({"status": "ok", "removed": db_name})
    return jsonify({"error": "not found"}), 404



# ---------------- Routes: API ----------------
@app.route("/api/dbs_list")
def api_dbs_list():
    return jsonify(dbs_list())

@app.route("/api/vector_dbs")
def list_vector_dbs():
    db_root = os.path.join(os.getcwd(), "database")
    dbs = []

    if not os.path.exists(db_root):
        os.makedirs(db_root)

    for entry in os.listdir(db_root):
        entry_path = os.path.join(db_root, entry)
        if os.path.isdir(entry_path):
            meta_file = os.path.join(entry_path, "metadata.json")
            if os.path.exists(meta_file):
                try:
                    with open(meta_file, "r", encoding="utf-8") as f:
                        metadata = json.load(f)
                except Exception as e:
                    metadata = {"error": f"Failed to read metadata: {str(e)}"}
            else:
                metadata = {"error": "No metadata.json found"}

            dbs.append({
                "name": entry,
                "meta": metadata
            })

    return jsonify(dbs)

@app.route("/api/models", methods=["GET"])
def api_models():
    engine = request.args.get("engine", "HuggingFaceEmbeddings")
    if engine.endswith("HuggingFaceEmbeddings"):
        # suggest a few good defaults; users can type other HF models too
        return jsonify(EmbeddingsEngine.get_huggingface_models())
    elif engine.endswith("OllamaEmbeddings"):
        # common embedding models in Ollama
        return jsonify(EmbeddingsEngine.get_ollama_models())
    elif engine.endswith("OpenAIEmbeddings"):
        # common embedding models in Ollama
        return jsonify(["text-embedding-3-small", "text-embedding-3-large"])
    else:
        return jsonify([]), 400

@app.route("/api/chunking_models", methods=["GET"])
def api_chunking_models():
    return jsonify(PromptsEngine.get_models())

@app.route("/api/llm_models", methods=["GET"])
def api_llm_models():
    if "LLM_MODELS" not in app.config:
        llm_models = get_ollama_llm_models()
        llm_models.append("gpt-5-mini")
        app.config["LLM_MODELS"] = llm_models

    return jsonify(app.config["LLM_MODELS"])

@app.route("/api/chunkers", methods=["GET"])
def get_chunkers():
    return jsonify(ChunkEngine.get_chunkers())

@app.route("/api/find_prompts", methods=["POST"])
def api_find_prompts():
    data = request.json or {}
    query = data.get("query", "").strip()
    chunking_model = data.get("chunkingModel")

    prompts_engine = PromptsEngine(chunking_model)
    prompts = prompts_engine.build_prompts(query)

    return jsonify({"prompts": prompts})

@app.route("/api/find_chunks", methods=["POST"])
def api_find_chunks():
    data = request.json or {}
    db_names = data.get("dbNames")
    query = data.get("query", "").strip()
    chunking_model = data.get("chunkingModel")
    top_k = int(data.get("topK", DEFAULT_TOP_K))

    if not db_names or not query:
        return jsonify({"error": "dbName and query are required"}), 400

    retriever_engines = []
    metas = []

    for db_name in db_names:
        retriever_engine = RetrieverEngine.load_retriever(DATABASE_ROOT, db_name)
        retriever_engines.append(retriever_engine)
        metas.append(retriever_engine.meta)

    prompts_engine = PromptsEngine(chunking_model)
    rag_engine = RAGEngine(retriever_engines, prompts_engine, chunking_model, top_k, metas)
    top, prompts = rag_engine.find_suitable_chunks(query)

    print("Find chunks:")
    meta = {
        "prompt_model" : chunking_model,
        "databases": metas,
    }
    print(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"User query: {query}")
    print (f"Generated prompts:")
    outs = [f"{d.metadata} ---\n{d.page_content}" for d in top]
    for out in outs:
        print(out)

    return jsonify({"chunks": [f"--- {d.metadata} ---\n{d.page_content}" for d in top], "prompts": prompts})

@app.route("/api/preview_chunks", methods=["POST"])
def preview_chunks():
    print("Chunks preview")
    try:
        if "files" not in request.files:
            return jsonify({"error": "no file uploaded"}), 400

        files = request.files.getlist("files")
        if not files:
            return jsonify({"error": "no files uploaded"}), 400

        files_info = json.loads(request.form.get("filesInfo", "[]"))

        all_chunks = []
        count = 1
        for file, info in zip(files, files_info):
            if file.filename == "":
                return jsonify({"error": "empty filename"}), 400
            if not allowed_file(file.filename):
                return jsonify({"error": "unsupported file type"}), 400

            file_name = file.filename
            document_name = info.get("documentName") if info.get("document_name") else file_name
            chunker =  info.get("chunker")
            chunk_size = int(info.get("chunkSize") or 500)
            text = file.read().decode("utf-8", errors="ignore")

            chunk_engine = ChunkEngine(document_name, str(count), chunker, chunk_size)
            documents = chunk_engine.split(text)

            parts = [f"File: {document_name} — total chunks: {len(documents)}\n"]
            for i, doc in enumerate(documents, start=1):
                parts.append(f"- Chunk {i} ---- {doc.metadata} ----\n{doc.page_content.strip()}\n")
            all_chunks.append("\n".join(parts))
            count += 1

        return jsonify({"ok": True, "chunks": "\n\n".join(all_chunks)})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/upload", methods=["POST"])
def api_upload():
    if "files" not in request.files:
        return jsonify({"error": "no file uploaded"}), 400

    files = request.files.getlist("files")
    if not files:
        return jsonify({"error": "no files uploaded"}), 400

    files_info = json.loads(request.form.get("filesInfo", "[]"))

    mode = request.form.get("mode", "Simple")
    engine = request.form.get("engine", "HuggingFaceEmbeddings")
    model = request.form.get("model", "")
    db_name = request.form.get("dbName", "").strip()

    all_docs = []
    file_metas = []
    count = 1
    for file, info in zip(files, files_info):
        file_meta: dict[str, str] = {}

        if file.filename == "":
            return jsonify({"error": "empty filename"}), 400
        if not allowed_file(file.filename):
            return jsonify({"error": "unsupported file type"}), 400

        file_name = file.filename
        document_name = info.get("documentName") if info.get("documentName") else file_name
        chunk_algorithm = info.get("chunker")
        chunk_size = int(info.get("chunkSize") or 1000)
        text = file.read().decode("utf-8", errors="ignore")

        chunk_engine = ChunkEngine(document_name, str(count), chunk_algorithm, chunk_size)
        documents = chunk_engine.split(text)

        all_docs.extend(documents)

        file_meta["file_name"] = file_name
        file_meta["document_name"] = document_name
        file_meta["chunking_algorithm"] = chunk_algorithm
        file_meta["chunk_size"] = f"{chunk_size}"
        file_metas.append(file_meta)

        count += 1

    if not all_docs:
        return jsonify({"error": "no valid files uploaded"}), 400

    retriever_engine = RetrieverEngine(mode, engine, model, DATABASE_ROOT, db_name)
    retriever_engine.build_retriever(all_docs, file_metas)

    return jsonify({"ok": True, "dbName": db_name})

@app.route("/api/run_ai", methods=["POST"])
def api_run_ai():
    data = request.json or {}
    db_names = data.get("dbNames")
    query = data.get("query", "").strip()
    prompt_model = data.get("promptModel")
    llm_model = data.get("llmModel") or "llama3"
    top_k = int(data.get("topK", DEFAULT_TOP_K))

    if not db_names or not query:
        return jsonify({"error": "dbNames and query are required"}), 400

    embeddings_engines = []
    metas = []

    for db_name in db_names:
        db_path = os.path.join(DATABASE_ROOT, db_name)
        meta = read_metadata(db_path)
        if not meta:
            return jsonify({"error": "metadata not found for selected DB"}), 404

        embeddings_engine = EmbeddingsEngine(db_path=db_path, engine=meta.get("embeddings_engine"), model_name=meta.get("embeddings_model"))
        embeddings_engines.append(embeddings_engine)
        metas.append(meta)

    prompts_engine = PromptsEngine(prompt_model)
    rag_engine = RAGEngine(embeddings_engines, prompts_engine, llm_model, top_k, meta=metas)
    answer, top = rag_engine.answer_query(query)

    return jsonify({"chunks": [f"--- {d.metadata} ---\n{d.page_content}" for d in top], "answer": answer})



def api_upload_old():
    if "files" not in request.files:
        return jsonify({"error": "no file uploaded"}), 400

    files = request.files.getlist("files")
    if not files:
        return jsonify({"error": "no files uploaded"}), 400

    files_info = json.loads(request.form.get("filesInfo", "[]"))

    engine = request.form.get("engine", "HuggingFaceEmbeddings")
    model = request.form.get("model", "")
    db_name_override = request.form.get("dbName", "")

    all_docs = []
    file_metas = []
    count = 1
    for file, info in zip(files, files_info):
        file_meta: dict[str, str] = {}

        if file.filename == "":
            return jsonify({"error": "empty filename"}), 400
        if not allowed_file(file.filename):
            return jsonify({"error": "unsupported file type"}), 400

        file_name = file.filename
        document_name = info.get("documentName") if info.get("documentName") else file_name
        chunk_algorithm = info.get("chunker")
        chunk_size = int(info.get("chunkSize") or 500)
        text = file.read().decode("utf-8", errors="ignore")

        chunk_engine = ChunkEngine(document_name, str(count), chunk_algorithm, chunk_size)
        documents = chunk_engine.split(text)

        all_docs.extend(documents)

        file_meta["file_name"] = file_name
        file_meta["document_name"] = document_name
        file_meta["chunking_algorithm"] = chunk_algorithm
        file_meta["chunk_size"] = f"{chunk_size}"
        file_metas.append(file_meta)

        count += 1

    if not all_docs:
        return jsonify({"error": "no valid files uploaded"}), 400

    # DB name
    db_name = db_name_override.strip()
    db_path = os.path.join(DATABASE_ROOT, db_name)
    os.makedirs(db_path, exist_ok=True)

    meta = {
       "embeddings_engine": engine,
        "embeddings_model": model or (engine == "HuggingFaceEmbeddings" and "sentence-transformers/all-MiniLM-L6-v2") or "nomic-embed-text",
        "documents": file_metas
    }

    # Build embeddings & persist Chroma
    embeddings_engine = EmbeddingsEngine(db_path=db_path, engine=engine, model_name=model)
    embeddings_engine.build(all_docs)

    # Write metadata
    write_metadata(db_path, meta)

    return jsonify({"ok": True, "dbName": db_name})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
