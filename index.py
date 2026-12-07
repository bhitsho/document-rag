import json
import chromadb
from sentence_transformers import SentenceTransformer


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
        path="./chroma_db"
    )

    collection = client.get_or_create_collection(
        name="report_chunks",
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

    model = SentenceTransformer("all-MiniLM-L6-v2")

    collection = build_index(chunks, model)

    print(f"Input chunks: {len(chunks)}")
    print(f"Stored chunks: {collection.count()}")
