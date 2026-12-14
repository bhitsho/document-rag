import argparse
import chromadb

from sentence_transformers import SentenceTransformer
from config import (
    EMBED_MODEL_NAME,
    DB_PATH,
    EXPERIMENTS,
    DEFAULT_K
)


def load_retriever(mode="raw"):

    if mode not in EXPERIMENTS:
        raise ValueError(f"Invalid experiment mode: {mode}")

    collection_name = EXPERIMENTS[mode]["collection_name"]

    model = SentenceTransformer(EMBED_MODEL_NAME)

    client = chromadb.PersistentClient(
        path=DB_PATH
    )

    collection = client.get_collection(
        name=collection_name,
        embedding_function=None
    )

    return model, collection


def retrieve(model, collection, questions, k=4):

    question_embeddings = model.encode(
        questions,
        normalize_embeddings=True
    )

    results = collection.query(
        query_embeddings=question_embeddings.tolist(),
        n_results=k,
        include=["documents", "metadatas", "distances"]
    )

    # Distance = 1 minus cosine similarity

    hits = []

    for i in range(len(questions)):

        question_hits = []

        for rank, (id_, metadata, distance, text) in enumerate(
            zip(
                results["ids"][i],
                results["metadatas"][i],
                results["distances"][i],
                results["documents"][i]
            ),
            start=1
        ):

            question_hits.append({
                "rank": rank,
                "id": id_,
                "page": metadata["page"],
                "distance": distance,
                "text": text
            })

        hits.append(question_hits)

    return hits


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=list(EXPERIMENTS.keys()),
        default="raw"
    )

    parser.add_argument(
        "--k",
        type=int,
        default=DEFAULT_K
    )

    args = parser.parse_args()

    if args.k <= 0:
        parser.error("k must be greater than zero")

    model, collection = load_retriever(args.mode)

    print(f"Extraction mode: {args.mode}")
    print(f"Collection: {collection.name}")
    print(f"Stored chunks: {collection.count()}")
    print(f"Retrieval k: {args.k}")

    questions = [
        "Which satellite mission supplies the imagery, and what are its resolution and revisit cycle?",
        "Which ten cities were studied?"
    ]

    results = retrieve(
        model,
        collection,
        questions,
        k=args.k
    )

    for question, hits in zip(questions, results):

        print(f"\nQuestion: {question}")

        for hit in hits:

            print(
                f"\nRank: {hit['rank']} | "
                f"Chunk: {hit['id']} | "
                f"Page: {hit['page']} | "
                f"Distance: {hit['distance']:.4f}"
            )

            print(hit["text"])


if __name__ == "__main__":
    main()