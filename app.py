import os
import json

from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from werkzeug.utils import secure_filename
import shutil

from src.ai.prompts_engine import PromptsEngine
from src.chunkers.chunk_engine import ChunkEngine
from src.embeddings.embeddings_engine import EmbeddingsEngine
from src.utils.file_utils import allowed_file, read_text_from_file
from src.utils.metadata import write_metadata, read_metadata
from src.ai.rag_engine import RAGEngine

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
    if engine == "HuggingFaceEmbeddings":
        # suggest a few good defaults; users can type other HF models too
        return jsonify(["sentence-transformers/all-MiniLM-L6-v2",
                        "sentence-transformers/all-mpnet-base-v2",
                        "intfloat/e5-base-v2"])
    elif engine == "OllamaEmbeddings":
        # common embedding models in Ollama
        return jsonify(["nomic-embed-text", "mxbai-embed-large", "bge-m3"])
    elif engine == "OpenAIEmbeddings":
        # common embedding models in Ollama
        return jsonify(["text-embedding-3-small", "text-embedding-3-large"])
    else:
        return jsonify([]), 400

@app.route("/api/chunking_models", methods=["GET"])
def api_chunking_models():
    return jsonify(PromptsEngine.get_models())

@app.route("/api/llm_models", methods=["GET"])
def api_llm_models():
    # You can extend this to query `ollama list` dynamically.
    return jsonify([
        "hf.co/bartowski/Llama-3.1-Tulu-3-8B-GGUF:Q4_K_M",
        "hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF:Q4_K_M",
        "gemma3:12b",
        "llama3.1",
        "hf.co/bartowski/aya-23-8B-GGUF:Q4_K_M",
        "gpt-5-mini"
    ])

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
    db_name = data.get("dbName")
    query = data.get("query", "").strip()
    chunking_model = data.get("chunkingModel")
    top_k = int(data.get("topK", DEFAULT_TOP_K))

    if not db_name or not query:
        return jsonify({"error": "dbName and query are required"}), 400

    db_path = os.path.join(DATABASE_ROOT, secure_filename(db_name))
    meta = read_metadata(db_path)
    if not meta:
        return jsonify({"error": "metadata not found for selected DB"}), 404

    embeddings_engine = EmbeddingsEngine(db_path=db_path, engine=meta.get("embeddings_engine"), model_name=meta.get("embeddings_model"))
    prompts_engine = PromptsEngine(chunking_model)
    rag_engine = RAGEngine(embeddings_engine, prompts_engine, chunking_model, top_k)
    top, prompts = rag_engine.find_sutable_chunks(query)

    print("Find chunks:")
    meta["prompt_model"]=chunking_model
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

        doc_names = []
        if "documentNames" in request.form:
            try:
                doc_names = json.loads(request.form["documentNames"])
            except Exception:
                doc_names = []

        all_chunks = []

        for idx,f in enumerate(files):
            try:
                if f.filename == "":
                    return jsonify({"error": "empty filename"}), 400
                if not allowed_file(f.filename):
                    return jsonify({"error": "unsupported file type"}), 400

                document_name = doc_names[idx] if idx < len(doc_names) and doc_names[idx] else os.path.splitext(f.filename)[0]

                chunk_algo = request.form.get("chunkAlgo", "recursive")
                chunk_size = int(request.form.get("chunkSize", 800))
                chunk_overlap = int(request.form.get("chunkOverlap", 100))

                filename = secure_filename(f.filename)
                save_path = os.path.join(UPLOAD_ROOT, filename)
                f.save(save_path)

                # read file text (simple handler; you can extend for PDFs)
                text = read_text_from_file(save_path)
                if not text.strip():
                    return jsonify({"error": "no extractable text"}), 400

                # Chunk
                chunker = ChunkEngine(document_name, chunk_algo, chunk_size, chunk_overlap)
                documents = chunker.split(text)

                parts = [f"File: {document_name} — total chunks: {len(documents)}\n"]

                for i, doc in enumerate(documents, start=1):
                    parts.append(f"- Chunk {i} ---- {doc.metadata} ----\n{doc.page_content.strip()}\n")
                all_chunks.append("\n".join(parts))
            finally:
                os.remove(save_path)
        return jsonify({"ok": True, "chunks": "\n\n".join(all_chunks)})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/run_ai", methods=["POST"])
def api_run_ai():
    data = request.json or {}
    db_name = data.get("dbName")
    query = data.get("query", "").strip()
    prompt_model = data.get("promptModel")
    llm_model = data.get("llmModel") or "llama3"
    top_k = int(data.get("topK", DEFAULT_TOP_K))

    if not db_name or not query:
        return jsonify({"error": "dbName and query are required"}), 400

    db_path = os.path.join(DATABASE_ROOT, secure_filename(db_name))
    meta = read_metadata(db_path)
    if not meta:
        return jsonify({"error": "metadata not found for selected DB"}), 404

    embeddings_engine = EmbeddingsEngine(db_path=db_path, engine=meta.get("embeddings_engine"), model_name=meta.get("embeddings_model"))
    prompts_engine = PromptsEngine(prompt_model)
    rag_engine = RAGEngine(embeddings_engine, prompts_engine, llm_model, top_k)
    answer, top = rag_engine.answer_query(query)

    return jsonify({"chunks": [f"--- {d.metadata} ---\n{d.page_content}" for d in top], "answer": answer})

@app.route("/api/upload", methods=["POST"])
def api_upload():
    files = request.files.getlist("files")
    if not files:
        return jsonify({"error": "no files uploaded"}), 400

    try:
        doc_names = json.loads(request.form.get("documentNames", "[]"))
    except Exception:
        doc_names = []

    engine = request.form.get("engine", "HuggingFaceEmbeddings")
    model = request.form.get("model", "")
    chunk_algo = request.form.get("chunkAlgo", "recursive")
    chunk_size = int(request.form.get("chunkSize", 800))
    chunk_overlap = int(request.form.get("chunkOverlap", 100))
    db_name_override = request.form.get("dbName", "")

    all_docs = []
    filenames = []

    for idx,f in enumerate(files):
        try:
            if f.filename == "":
                return jsonify({"error": "empty filename"}), 400
            if not allowed_file(f.filename):
                return jsonify({"error": "unsupported file type"}), 400

            filename = secure_filename(f.filename)
            filenames.append(filename)
            save_path = os.path.join(UPLOAD_ROOT, filename)
            f.save(save_path)

            # read file text (simple handler; you can extend for PDFs)
            text = read_text_from_file(save_path)

            if not text.strip():
                return jsonify({"error": "no extractable text"}), 400

            document_name = doc_names[idx] if idx < len(doc_names) and doc_names[idx] else os.path.splitext(filename)[0]
            # Chunk
            chunker = ChunkEngine(document_name, chunk_algo, chunk_size, chunk_overlap)
            docs = chunker.split(text)
            all_docs.extend(docs)
        finally:
            os.remove(save_path)

    if not all_docs:
        return jsonify({"error": "no valid files uploaded"}), 400

    # DB name
    base_db_name = db_name_override.strip() or os.path.splitext(filename)[0]
    db_name = secure_filename(base_db_name)
    db_path = os.path.join(DATABASE_ROOT, db_name)
    os.makedirs(db_path, exist_ok=True)

    # Build embeddings & persist Chroma
    embeddings_engine = EmbeddingsEngine(db_path=db_path, engine=engine, model_name=model)
    embeddings_engine.build(docs)

    # Write metadata
    write_metadata(db_path, {
        "chunking_algorithm": chunk_algo,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "embeddings_engine": engine,
        "embeddings_model": model or (engine == "HuggingFaceEmbeddings" and "sentence-transformers/all-MiniLM-L6-v2") or "nomic-embed-text",
        "document_names": doc_names
    })

    return jsonify({"ok": True, "dbName": db_name})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
