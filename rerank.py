from sentence_transformers import CrossEncoder

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"


def load_reranker():
    return CrossEncoder(RERANKER_MODEL)

def rerank_hits(
    reranker,
    question: str,
    hits: list[dict],
    k: int = 8
) -> list[dict]:

    if k <= 0:
        raise ValueError("k must be greater than zero")

    if not hits:
        return []

    # Create question-chunk pairs
    pairs = [
        (question, hit["text"])
        for hit in hits
    ]

    # Calculate relevance scores
    scores = reranker.predict(pairs)

    reranked_hits = []

    for rank, (hit, score) in enumerate(
        zip(hits, scores),
        start=1
    ):

        updated_hit = hit.copy()

        updated_hit["original_rank"] = rank
        updated_hit["rerank_score"] = float(score)

        reranked_hits.append(updated_hit)

    # Sort by descending relevance score
    reranked_hits.sort(
        key=lambda hit: hit["rerank_score"],
        reverse=True
    )

    # Select top-k chunks
    final_hits = reranked_hits[:k]

    # Assign new ranks
    for rank, hit in enumerate(final_hits, start=1):
        hit["rank"] = rank

    return final_hits

def rerank_batch(
    reranker,
    questions: list[str],
    hits: list[list[dict]],
    k: int = 8
) -> list[list[dict]]:

    if len(questions) != len(hits):
        raise ValueError(
            "Number of questions must match number of hit lists"
        )

    results = []

    for question, question_hits in zip(questions, hits):

        reranked_hits = rerank_hits(
            reranker,
            question,
            question_hits,
            k=k
        )

        results.append(reranked_hits)

    return results


if __name__ == "__main__":

    from retrieve_hybrid import (
        load_hybrid_retriever,
        retrieve_hybrid
    )

    model, collection, bm25, chunks = load_hybrid_retriever()

    reranker = load_reranker()

    questions = [
        "Which ten cities were studied?",
        "What are the training settings and parameter count of MSTFA's TIFF branch?"
    ]

    hits = retrieve_hybrid(
        model,
        collection,
        bm25,
        chunks,
        questions,
        k=20,
        candidate_k=20,
        rrf_constant=60
    )

    results = rerank_batch(
        reranker,
        questions,
        hits,
        k=8
    )

    for question, question_hits in zip(questions, results):

        print(f"\nQuestion: {question}")

        for hit in question_hits:
            print(
                f"Rank: {hit['rank']} | "
                f"Original rank: {hit['original_rank']} | "
                f"Page: {hit['page']} | "
                f"Score: {hit['rerank_score']:.4f}"
            )

    assert len(results) == len(questions)
    assert all(len(hits) <= 8 for hits in results)

    print("\nAll validation checks passed.")