from sentence_transformers import SentenceTransformer
import chromadb
import os
from dotenv import load_dotenv

load_dotenv()
EMBED_MODEL_NAME=os.getenv("EMBED_MODEL_NAME")
COLLECTION_NAME=os.getenv("COLLECTION_NAME")
DB_PATH=os.getenv("DB_PATH")


def load_retriever():

    model = SentenceTransformer(EMBED_MODEL_NAME)

    client = chromadb.PersistentClient(
        path=DB_PATH
    )

    collection = client.get_collection(
        name=COLLECTION_NAME,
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
    #distance = 1 minus cosine similarity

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


if __name__ == "__main__":

    model, collection = load_retriever()

    questions = ["Which satellite mission supplies the imagery, and what are its resolution and revisit cycle?", "Which ten cities were studied?"]

    results = retrieve(model, collection, questions, k=3)
