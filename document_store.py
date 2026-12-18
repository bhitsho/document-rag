import json
import re
from pathlib import Path
import chromadb
from config import DB_PATH

DOCUMENT_STORAGE_DIR = Path("storage_documents")

def list_documents() -> list[dict]:

    if not DOCUMENT_STORAGE_DIR.exists():
        return []

    documents = []

    for document_dir in DOCUMENT_STORAGE_DIR.iterdir():

        if not document_dir.is_dir():
            continue

        metadata_path = document_dir / "metadata.json"

        if not metadata_path.is_file():
            continue

        with open(metadata_path, encoding="utf-8") as f:
            metadata = json.load(f)

        documents.append(metadata)

    documents.sort(
        key=lambda document: document["created_at"],
        reverse=True
    )

    return documents

def get_document_dir(document_id: str) -> Path:

    if not re.fullmatch(r"[a-f0-9]{64}", document_id):
        raise ValueError("Invalid document ID")

    document_dir = DOCUMENT_STORAGE_DIR / document_id

    if not document_dir.is_dir():
        raise FileNotFoundError("Document not found")

    return document_dir

def load_document_metadata(document_id: str) -> dict:

    document_dir = get_document_dir(document_id)

    metadata_path = document_dir / "metadata.json"

    with open(metadata_path, encoding="utf-8") as f:
        return json.load(f)

def load_document_pages(document_id: str) -> list[dict]:

    document_dir = get_document_dir(document_id)

    pages_path = document_dir / "pages.json"

    with open(pages_path, encoding="utf-8") as f:
        return json.load(f)

def load_document_collection(document_id: str):

    metadata = load_document_metadata(document_id)

    client = chromadb.PersistentClient(path=DB_PATH)

    collection = client.get_collection(
        name=metadata["collection_name"],
        embedding_function=None
    )

    if collection.count() != metadata["chunk_count"]:
        raise RuntimeError("Incomplete document index")

    return collection

def load_document_chunks(document_id: str) -> list[dict]:

    collection = load_document_collection(document_id)

    stored = collection.get(
        include=["documents", "metadatas"]
    )

    chunks = []

    for chunk_id, text, metadata in zip(
        stored["ids"],
        stored["documents"],
        stored["metadatas"]
    ):

        chunks.append({
            "id": chunk_id,
            "page": metadata["page"],
            "text": text
        })

    # Preserve original chunk ordering
    chunks.sort(key=lambda chunk: int(chunk["id"]))

    return chunks

if __name__ == "__main__":

    documents = list_documents()

    if not documents:
        raise RuntimeError("No stored documents found")

    document_id = documents[0]["document_id"]

    metadata = load_document_metadata(document_id)
    pages = load_document_pages(document_id)
    collection = load_document_collection(document_id)
    chunks = load_document_chunks(document_id)

    print(f"Filename: {metadata['filename']}")
    print(f"Total pages: {len(pages)}")
    print(f"Stored vectors: {collection.count()}")
    print(f"Loaded chunks: {len(chunks)}")

    assert len(pages) == metadata["page_count"]
    assert len(chunks) == metadata["chunk_count"]

    print("\nFirst chunk:")
    print(chunks[0])

    print("\nAll validation checks passed.")