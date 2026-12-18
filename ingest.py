import json
import shutil
from pathlib import Path
from datetime import datetime, timezone
import pymupdf
from extract import extract_processed_page
from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter
from chunk_llamaindex import (
    tokenize,
    nodes_to_chunks,
    count_tokens
)
import hashlib
from index import build_index
from config import EMBED_MODEL_NAME
from sentence_transformers import SentenceTransformer
import chromadb
from config import DB_PATH


DOCUMENT_STORAGE_DIR = Path("storage_documents")

def ingest_pdf(filename: str, model) -> dict:

    document_id = generate_document_id(filename)
    collection_name = f"doc_{document_id}"

    document_dir = DOCUMENT_STORAGE_DIR / document_id
    metadata_path = document_dir / "metadata.json"

    client = chromadb.PersistentClient(path=DB_PATH)

    existing_collections = {
        collection.name
        for collection in client.list_collections()
    }

    # Reuse an already indexed document
    if metadata_path.exists():

        with open(metadata_path, encoding="utf-8") as f:
            metadata = json.load(f)

        if collection_name not in existing_collections:
            raise RuntimeError("Document index is missing")

        if not (document_dir / "pages.json").is_file():
            raise RuntimeError("Extracted pages are missing")

        if not (document_dir / "original.pdf").is_file():
            raise RuntimeError("Original PDF is missing")

        collection = client.get_collection(
            name=collection_name,
            embedding_function=None
        )

        if collection.count() != metadata["chunk_count"]:
            raise RuntimeError("Incomplete document index")

        print("Document already indexed. Reusing existing index.")

        return metadata

    # Detect incomplete ingestion
    if document_dir.exists():
        raise RuntimeError("Incomplete document storage exists")

    if collection_name in existing_collections:
        raise RuntimeError(
            f"Collection {collection_name} exists without document metadata"
        )

    # Extract, chunk and validate
    pages = extract_document(filename)

    documents = pages_to_documents(pages)

    chunks = chunk_documents(documents, model.tokenizer)

    validate_chunks(
        chunks,
        model.tokenizer,
        max_tokens=model.max_seq_length
    )

    # Build index
    collection = build_index(
        chunks,
        model,
        collection_name
    )

    if collection.count() != len(chunks):
        raise RuntimeError("Stored chunk count does not match input")

    # Save document files and metadata
    metadata = save_document(
        filename,
        document_id,
        collection_name,
        pages,
        chunks
    )

    return metadata

def save_document(
    filename: str,
    document_id: str,
    collection_name: str,
    pages: list[dict],
    chunks: list[dict]
) -> dict:

    document_dir = DOCUMENT_STORAGE_DIR / document_id

    # Create document-specific directory
    document_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    # Copy the original PDF
    shutil.copy2(
        filename,
        document_dir / "original.pdf"
    )

    # Save extracted pages
    with open(
        document_dir / "pages.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            pages,
            f,
            indent=4,
            ensure_ascii=False
        )

    # Prepare document metadata
    metadata = {
        "document_id": document_id,
        "filename": Path(filename).name,
        "collection_name": collection_name,
        "page_count": len(pages),
        "chunk_count": len(chunks),
        "embedding_model": EMBED_MODEL_NAME,
        "chunk_size": 180,
        "chunk_overlap": 30,
        "start_page": 1,
        "serialize_tables": True,
        "created_at": datetime.now(timezone.utc).isoformat()
    }

    # Save metadata last to mark completed storage
    with open(
        document_dir / "metadata.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            metadata,
            f,
            indent=4,
            ensure_ascii=False
        )

    return metadata


def generate_document_id(filename: str) -> str:
    hasher = hashlib.sha256()

    with open(filename, "rb") as f:

        while block := f.read(1024 * 1024):
            hasher.update(block)

    return hasher.hexdigest()


def extract_document(
    filename: str,
    start_page: int = 1,
    serialize_tables: bool = True
) -> list[dict]:

    pages_data = []

    with pymupdf.open(filename) as doc:

        if not 1 <= start_page <= len(doc):
            raise ValueError(
                f"start_page must be between 1 and {len(doc)}"
            )

        for page in doc[start_page - 1:]:

            text = extract_processed_page(
                page,
                serialize_tables=serialize_tables,
                repair_tables=False
            )

            pages_data.append({
                "page": page.number + 1,
                "text": text
            })

    return pages_data

def pages_to_documents(pages: list[dict]) -> list[Document]:

    documents = []

    for page in pages:

        if not page["text"].strip():
            continue

        document = Document(
            text=page["text"],
            metadata={"page": page["page"]},
            id_=f"page_{page['page']}"
        )

        documents.append(document)

    return documents

def chunk_documents(
    documents: list[Document],
    tokenizer,
    chunk_size: int = 180,
    chunk_overlap: int = 30
) -> list[dict]:

    splitter = SentenceSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        tokenizer=lambda text: tokenize(text, tokenizer)
    )

    nodes = splitter.get_nodes_from_documents(documents)

    chunks = nodes_to_chunks(nodes)

    return chunks


def validate_chunks(
    chunks: list[dict],
    tokenizer,
    max_tokens: int = 256
) -> None:

    if not chunks:
        raise ValueError("No chunks generated")

    seen_ids = set()
    token_counts = []

    for chunk in chunks:

        chunk_id = chunk["id"]

        if chunk_id in seen_ids:
            raise ValueError(f"Duplicate chunk ID: {chunk_id}")

        seen_ids.add(chunk_id)

        if not chunk["text"].strip():
            raise ValueError(f"Chunk {chunk_id} contains empty text")

        if chunk["page"] <= 0:
            raise ValueError(f"Chunk {chunk_id} has an invalid page number")

        token_count = count_tokens(
            chunk["text"],
            tokenizer
        )

        if token_count > max_tokens:
            raise ValueError(
                f"Chunk {chunk_id} exceeds the token limit: "
                f"{token_count}/{max_tokens}"
            )

        token_counts.append(token_count)

    print("\n========== CHUNK VALIDATION ==========")
    print(f"Total chunks: {len(chunks)}")
    print(f"Unique chunk IDs: {len(seen_ids)}")
    print(f"Minimum tokens: {min(token_counts)}")
    print(f"Maximum tokens: {max(token_counts)}")
    print(f"Mean tokens: {sum(token_counts) / len(token_counts):.2f}")
    print("Oversized chunks: 0")
    print("All validation checks passed.")

if __name__ == "__main__":

    import os
    from dotenv import load_dotenv

    load_dotenv()

    filename = os.getenv("PDF_PATH")

    if not filename:
        raise ValueError("PDF_PATH is not set")

    model = SentenceTransformer(EMBED_MODEL_NAME)

    metadata = ingest_pdf(filename, model)

    print("\n========== DOCUMENT METADATA ==========")
    print(json.dumps(metadata, indent=4))