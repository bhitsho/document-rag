import re
import json
from rank_bm25 import BM25Okapi
import numpy as np

def tokenize_sparse(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold())

def load_sparse_retriever(filename: str):

    with open(filename, encoding="utf-8") as f:
        chunks = json.load(f)

    tokenized_list = []

    for chunk in chunks:
        tokenized_list.append(
            tokenize_sparse(chunk["text"])
        )

    bm25 = BM25Okapi(tokenized_list)

    return bm25, chunks

def retrieve_sparse(
    bm25,
    chunks: list[dict],
    questions: list[str],
    k: int = 8
) -> list[list[dict]]:

    if k <= 0:
        raise ValueError("k must be greater than zero")

    results = []

    for question in questions:

        query_tokens = tokenize_sparse(question)

        scores = bm25.get_scores(query_tokens)

        ranked_indices = np.argsort(-scores, kind="stable")

        question_hits = []

        for index in ranked_indices[:k]:

            score = float(scores[index])

            if score <= 0:
                continue

            chunk = chunks[index]

            question_hits.append({
                "id": chunk["id"],
                "page": chunk["page"],
                "text": chunk["text"],
                "bm25_score": score
            })

        results.append(question_hits)

    return results
    

if __name__ == "__main__":

    bm25, chunks = load_sparse_retriever(
        "chunks_sentence_safe.json"
    )

    questions = [
        "What are the training settings and parameter count of MSTFA's TIFF branch?"
    ]

    results = retrieve_sparse(bm25, chunks, questions, k=8)

    for rank, hit in enumerate(results[0], start=1):

        print(f"\nRank: {rank}")
        print(f"Chunk ID: {hit['id']}")
        print(f"Page: {hit['page']}")
        print(f"BM25 score: {hit['bm25_score']:.4f}")
        print(f"Text: {hit['text'][:200]}")

    