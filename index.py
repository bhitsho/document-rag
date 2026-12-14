import json
import argparse
import chromadb

from sentence_transformers import SentenceTransformer
from config import EMBED_MODEL_NAME, DB_PATH, EXPERIMENTS
from token_utils import count_tokens


def build_index(chunks, model, collection_name):

    if not chunks:
        raise ValueError("No chunks provided for indexing")

    # Prepare data
    texts = [chunk["text"] for chunk in chunks]
    ids = [str(chunk["id"]) for chunk in chunks]
    metadatas = [
        {"page": chunk["page"]} for chunk in chunks
    ]

    # Validate unique IDs
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate chunk IDs detected")

    # Validate token limits
    for chunk in chunks:
        if count_tokens(chunk["text"], model.tokenizer) > model.max_seq_length:
            raise ValueError(
                f"Chunk {chunk['id']} exceeds the embedding token limit"
            )

    # Connect to ChromaDB
    client = chromadb.PersistentClient(path=DB_PATH)

    # Prevent accidental modification of existing collections
    existing_collections = [
        collection.name for collection in client.list_collections()
    ]

    if collection_name in existing_collections:
        raise ValueError(
            f"Collection '{collection_name}' already exists"
        )

    # Generate embeddings
    embeddings = model.encode(
        texts,
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    # Create a new collection
    collection = client.create_collection(
        name=collection_name,
        configuration={
            "hnsw": {
                "space": "cosine"
            }
        },
        embedding_function=None
    )

    # Store chunks and embeddings
    collection.upsert(
        ids=ids,
        documents=texts,
        embeddings=embeddings.tolist(),
        metadatas=metadatas
    )

    return collection


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=list(EXPERIMENTS.keys()),
        default="raw"
    )

    args = parser.parse_args()

    experiment = EXPERIMENTS[args.mode]

    chunks_file = experiment["chunks_file"]
    collection_name = experiment["collection_name"]

    # Load chunks
    with open(chunks_file, encoding="utf-8") as f:
        chunks = json.load(f)

    # Load embedding model
    model = SentenceTransformer(EMBED_MODEL_NAME)

    # Build index
    collection = build_index(
        chunks,
        model,
        collection_name
    )

    # Display indexing statistics
    print(f"\nExtraction mode: {args.mode}")
    print(f"Embedding model: {EMBED_MODEL_NAME}")
    print(f"Database path: {DB_PATH}")
    print(f"Collection name: {collection_name}")
    print(f"Input file: {chunks_file}")
    print(f"Input chunks: {len(chunks)}")
    print(f"Stored chunks: {collection.count()}")

    if collection.count() != len(chunks):
        raise RuntimeError("Stored chunk count does not match input")

    print("Index built successfully.")


if __name__ == "__main__":
    main()