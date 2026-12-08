import json
import chromadb
from sentence_transformers import SentenceTransformer
import os
from dotenv import load_dotenv

load_dotenv()
EMBED_MODEL_NAME=os.getenv("EMBED_MODEL_NAME")
COLLECTION_NAME=os.getenv("COLLECTION_NAME")
DB_PATH=os.getenv("DB_PATH")


def build_index(chunks, model):

    texts = [chunk["text"] for chunk in chunks]
    ids = [str(chunk["id"]) for chunk in chunks]
    metadatas = [
        {"page": chunk["page"]} for chunk in chunks
    ]

    embeddings = model.encode(
        texts,
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    client = chromadb.PersistentClient(
        path=DB_PATH
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        configuration={
            "hnsw": {
                "space": "cosine"
            }
        },
        embedding_function=None
    )

    collection.upsert(
        ids=ids,
        documents=texts,
        embeddings=embeddings.tolist(),
        metadatas=metadatas
    )

    return collection



if __name__ == "__main__":

    with open("chunks.json", encoding="utf-8") as f:
        chunks = json.load(f)

    model = SentenceTransformer(EMBED_MODEL_NAME)

    collection = build_index(chunks, model)

    print(f"Input chunks: {len(chunks)}")
    print(f"Stored chunks: {collection.count()}")
