import os

ALLOWED_EXTENSIONS = { "txt", "md", "pdf" }

def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

def read_text_from_file(path: str) -> str:
    # Minimal extractor: treat as UTF-8 text. You can extend to robust PDF extraction with pdfminer.
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    except Exception:
        return ""
