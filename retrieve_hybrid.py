from retrieve import load_retriever, retrieve
from retrieve_sparse import (
    load_sparse_retriever,
    retrieve_sparse
)

def reciprocal_rank_fusion(
    dense_hits: list[dict],
    sparse_hits: list[dict],
    k: int = 8,
    rrf_constant: int = 60
) -> list[dict]:

    if k <= 0:
        raise ValueError("k must be greater than zero")

    if rrf_constant <= 0:
        raise ValueError("rrf_constant must be greater than zero")

    fused_hits = {}

    # Process dense retrieval results
    for rank, hit in enumerate(dense_hits, start=1):

        chunk_id = str(hit["id"])

        fused_hits[chunk_id] = {
            "id": chunk_id,
            "page": hit["page"],
            "text": hit["text"],
            "dense_rank": rank,
            "sparse_rank": None,
            "distance": float(hit["distance"]),
            "bm25_score": None,
            "rrf_score": 1 / (rrf_constant + rank)
        }

    # Process sparse retrieval results
    for rank, hit in enumerate(sparse_hits, start=1):

        chunk_id = str(hit["id"])

        contribution = 1 / (rrf_constant + rank)

        # Chunk already retrieved by dense search
        if chunk_id in fused_hits:

            fused_hits[chunk_id]["sparse_rank"] = rank
            fused_hits[chunk_id]["bm25_score"] = float(
                hit["bm25_score"]
            )
            fused_hits[chunk_id]["rrf_score"] += contribution

        # Chunk retrieved only by sparse search
        else:

            fused_hits[chunk_id] = {
                "id": chunk_id,
                "page": hit["page"],
                "text": hit["text"],
                "dense_rank": None,
                "sparse_rank": rank,
                "distance": None,
                "bm25_score": float(hit["bm25_score"]),
                "rrf_score": contribution
            }

    # Sort by combined RRF score
    ranked_hits = sorted(
        fused_hits.values(),
        key=lambda hit: hit["rrf_score"],
        reverse=True
    )

    # Select top-k results
    final_hits = ranked_hits[:k]

    # Assign final fused ranks
    for rank, hit in enumerate(final_hits, start=1):
        hit["rank"] = rank

    return final_hits

def load_hybrid_retriever():

    model, collection = load_retriever("sentence")

    bm25, chunks = load_sparse_retriever(
        "chunks_sentence_safe.json"
    )

    return model, collection, bm25, chunks

def retrieve_hybrid(
    model,
    collection,
    bm25,
    chunks: list[dict],
    questions: list[str],
    k: int = 8,
    candidate_k: int = 20,
    rrf_constant: int = 60
) -> list[list[dict]]:

    if k <= 0:
        raise ValueError("k must be greater than zero")

    if candidate_k < k:
        raise ValueError("candidate_k must be greater than or equal to k")

    if rrf_constant <= 0:
        raise ValueError("rrf_constant must be greater than zero")

    if not questions:
        return []

    # Retrieve dense candidates
    dense_results = retrieve(
        model,
        collection,
        questions,
        k=candidate_k
    )

    # Retrieve sparse candidates
    sparse_results = retrieve_sparse(
        bm25,
        chunks,
        questions,
        k=candidate_k
    )

    # Fuse results for each question
    results = []

    for dense_hits, sparse_hits in zip(
        dense_results,
        sparse_results
    ):

        fused_hits = reciprocal_rank_fusion(
            dense_hits,
            sparse_hits,
            k=k,
            rrf_constant=rrf_constant
        )

        results.append(fused_hits)

    return results


if __name__ == "__main__":

    model, collection, bm25, chunks = load_hybrid_retriever()

    questions = [
        "Which ten cities were studied?",
        "What are the training settings and parameter count of MSTFA's TIFF branch?"
    ]

    results = retrieve_hybrid(
        model,
        collection,
        bm25,
        chunks,
        questions,
        k=8,
        candidate_k=20,
        rrf_constant=60
    )

    for question, hits in zip(questions, results):

        print(f"\nQuestion: {question}")
        print(f"Retrieved chunks: {len(hits)}")

        for hit in hits:

            print(
                f"Rank: {hit['rank']} | "
                f"ID: {hit['id']} | "
                f"Page: {hit['page']} | "
                f"RRF: {hit['rrf_score']:.6f}"
            )

    assert len(results) == len(questions)

    for hits in results:

        ids = [hit["id"] for hit in hits]

        assert len(hits) <= 8
        assert len(ids) == len(set(ids))

    print("\nAll validation checks passed.")