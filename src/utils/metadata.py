import os, json

def metadata_path(db_path: str) -> str:
    return os.path.join(db_path, "metadata.json")

def write_metadata(db_path: str, meta: dict) -> None:
    with open(metadata_path(db_path), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

def read_metadata(db_path: str):
    try:
        with open(metadata_path(db_path), "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None
