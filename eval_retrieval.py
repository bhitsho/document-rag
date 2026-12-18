import json
import sys
import argparse
from statistics import mean
from collections import defaultdict
from retrieve import load_retriever, retrieve
from config import EXPERIMENTS

SCORE_FIELDS = {
    "dense": ("distance", "Distance"),
    "sparse": ("bm25_score", "BM25"),
    "hybrid": ("rrf_score", "RRF"),
    "reranked": ("rerank_score", "Rerank")
}

def score_hit(expected_pages, question_hits, cutoff):

    retrieved_pages = {
        hit["page"] for hit in question_hits[:cutoff]
    }

    return int(bool(expected_pages & retrieved_pages))


def get_first_hit_rank(expected_pages, question_hits):

    for rank, hit in enumerate(question_hits, start=1):
        if hit["page"] in expected_pages:
            return rank

    return None


def evaluate_retrieval(question_list, hits):

    records = []

    for i, item in enumerate(question_list):

        question_type = item["type"]
        question_hits = hits[i][:8]

        retrieved_pages = [
            hit["page"] for hit in question_hits
        ]

        # Initialize metrics
        hit_at_4 = None
        hit_at_8 = None
        all_pages_at_8 = None
        first_hit_rank = None

        # Score only answerable questions
        if not question_type.startswith("unanswerable"):

            expected_pages = set(item["source_pages"])

            if not expected_pages:
                raise ValueError(
                    f"No source pages for question {item['id']}"
                )

            hit_at_4 = score_hit(
                expected_pages, question_hits, cutoff=4
            )

            hit_at_8 = score_hit(
                expected_pages, question_hits, cutoff=8
            )

            first_hit_rank = get_first_hit_rank(
                expected_pages, question_hits
            )

            # All@8 is only applicable to multi-passage
            if question_type == "multi_passage":

                all_pages_at_8 = int(
                    expected_pages.issubset(
                        set(retrieved_pages)
                    )
                )

        records.append({
            "id": item["id"],
            "type": question_type,
            "hit_at_4": hit_at_4,
            "hit_at_8": hit_at_8,
            "all_pages_at_8": all_pages_at_8,
            "first_hit_rank": first_hit_rank,
            "retrieved_pages": retrieved_pages,
            "top_distance": (
                question_hits[0].get("distance")
                if question_hits else None
            ),
            "top_bm25_score": (
                question_hits[0].get("bm25_score")
                if question_hits else None
            ),
            "top_rrf_score": (
                question_hits[0].get("rrf_score")
                if question_hits else None
            ),
            "top_rerank_score": (
                question_hits[0].get("rerank_score")
                if question_hits else None
            ),
            "retrieved_ids": [hit["id"] for hit in question_hits],
            "original_ranks": [
                hit.get("original_rank") for hit in question_hits
            ],
            "rerank_scores": [
                hit.get("rerank_score") for hit in question_hits
            ]
        })

    return records


def format_score(value, strategy):
    if value is None:
        return "-"
    return f"{value:.6f}" if strategy == "hybrid" else f"{value:.4f}"


def print_table(records, strategy="dense"):

    score_key, score_label = SCORE_FIELDS[strategy]

    print("\n----- Individual Results -----\n")

    print(
        f"{'ID':<5}"
        f"{'Type':<28}"
        f"{'Hit@4':<8}"
        f"{'Hit@8':<8}"
        f"{'All@8':<8}"
        f"{'Rank':<8}"
        f"{score_label:<12}"
        f"Pages"
    )

    print("-" * 120)

    for r in records:

        score_str = format_score(r[f"top_{score_key}"], strategy)

        print(
            f"{str(r['id']):<5}"
            f"{r['type']:<28}"
            f"{format_metric(r['hit_at_4']):<8}"
            f"{format_metric(r['hit_at_8']):<8}"
            f"{format_metric(r['all_pages_at_8']):<8}"
            f"{format_metric(r['first_hit_rank']):<8}"
            f"{score_str:<12}"
            f"{r['retrieved_pages']}"
        )


def format_metric(value):

    return str(value) if value is not None else "-"


def print_metrics(label, records):

    if not records:
        return

    hit4 = mean(r["hit_at_4"] for r in records)

    hit8 = mean(r["hit_at_8"] for r in records)

    # Misses contribute 0 to MRR
    mrr = mean(
        1 / r["first_hit_rank"]
        if r["first_hit_rank"] is not None else 0
        for r in records
    )

    # Only multi-passage questions have All@8
    all_page_scores = [
        r["all_pages_at_8"]
        for r in records
        if r["all_pages_at_8"] is not None
    ]

    all8 = (
        f"{mean(all_page_scores):.2%}"
        f" (n={len(all_page_scores)})"
        if all_page_scores else "N/A"
    )

    print(
        f"{label} (n={len(records)}): "
        f"Hit@4={hit4:.2%}, "
        f"Hit@8={hit8:.2%}, "
        f"All@8={all8}, "
        f"MRR@8={mrr:.4f}"
    )


def print_summary(records):

    scored_records = [
        r for r in records
        if r["hit_at_8"] is not None
    ]

    print("\n----- Evaluation Summary -----")

    print_metrics("Overall", scored_records)

    groups = defaultdict(list)

    for record in scored_records:
        groups[record["type"]].append(record)

    print("\n----- By Question Type -----")

    for question_type, group in groups.items():

        print_metrics(question_type, group)

    print(
        f"\nUnanswerable questions skipped: "
        f"{len(records) - len(scored_records)}"
    )


def print_diagnostics(question_list, hits, records, strategy="dense"):

    score_key, score_label = SCORE_FIELDS[strategy]

    print("\n----- Misses at k=8 -----")

    for i, record in enumerate(records):

        if record["hit_at_8"] == 0:

            print(f"\nQuestion ID: {record['id']}")
            print(f"Question: {question_list[i]['question']}")
            print(f"Expected pages: {question_list[i]['source_pages']}")

            for rank, hit in enumerate(hits[i][:3], start=1):

                print(f"\nRank: {rank}")
                print(f"Page: {hit['page']}")
                print(f"{score_label}: {format_score(hit.get(score_key), strategy)}")
                print(f"Text: {hit['text']}")

            print("-" * 60)

    print("\n----- Unanswerable Questions -----")

    for i, record in enumerate(records):

        if record["type"].startswith("unanswerable"):

            print(f"\nQuestion ID: {record['id']}")
            print(f"Question: {question_list[i]['question']}")

            for rank, hit in enumerate(hits[i][:3], start=1):

                print(
                    f"Rank: {rank} | "
                    f"Page: {hit['page']} | "
                    f"{score_label}: {format_score(hit.get(score_key), strategy)}"
                )


if __name__ == "__main__":

    # Windows Unicode encoding fix
    sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "version",
        help="Evaluation version label, e.g. exp2a"
    )

    parser.add_argument(
        "--mode",
        choices=list(EXPERIMENTS.keys()),
        default="raw"
    )

    parser.add_argument(
        "--strategy",
        choices=["dense", "sparse", "hybrid"],
        default="dense",
        help="Retrieval strategy used for evaluation"
    )

    parser.add_argument(
        "--candidate-k",
        type=int,
        default=20,
        help="Candidates retrieved by each branch during hybrid retrieval"
    )

    parser.add_argument(
        "--rrf-constant",
        type=int,
        default=60,
        help="Reciprocal Rank Fusion smoothing constant"
    )

    parser.add_argument(
        "--rerank",
        action="store_true",
        help="Enable cross-encoder reranking"
    )

    parser.add_argument(
        "--rerank-k",
        type=int,
        default=20,
        help="Number of candidates supplied to the reranker"
    )

    args = parser.parse_args()

    k = 8
    retrieval_k = args.rerank_k if args.rerank else k

    if args.rerank and args.rerank_k < k:
        parser.error("--rerank-k must be at least 8")

    if args.strategy in ("sparse", "hybrid") and args.mode != "sentence":
        parser.error("Sparse and hybrid evaluation currently require --mode sentence")

    if args.mode == "hierarchical":
        parser.error("Hierarchical retrieval requires its own evaluation adapter")

    if args.strategy == "hybrid" and args.candidate_k < retrieval_k:
        parser.error(
            "--candidate-k must be at least the requested retrieval depth "
            "(--rerank-k when reranking is enabled, otherwise 8)"
        )

    if args.rrf_constant <= 0:
        parser.error("--rrf-constant must be greater than zero")

    output_file = f"results_{args.version}.json"

    # Avoid overwriting previous results
    from pathlib import Path

    if Path(output_file).exists():
        parser.error(f"{output_file} already exists")

    # Load evaluation questions
    with open("questions.json", encoding="utf-8") as f:
        question_list = json.load(f)

    questions = [
        item["question"] for item in question_list
    ]

    # Initialize the selected retrieval strategy
    collection_name = None

    if args.strategy == "dense":

        model, collection = load_retriever(args.mode)
        collection_name = collection.name
        stored_chunks = collection.count()

    elif args.strategy == "sparse":

        from retrieve_sparse import load_sparse_retriever, retrieve_sparse

        bm25, chunks = load_sparse_retriever(
            EXPERIMENTS["sentence"]["chunks_file"]
        )
        stored_chunks = len(chunks)

    else:

        from retrieve_hybrid import load_hybrid_retriever, retrieve_hybrid

        model, collection, bm25, chunks = load_hybrid_retriever()
        collection_name = collection.name
        stored_chunks = collection.count()

    reranker_model = None

    if args.rerank:
        from rerank import RERANKER_MODEL, load_reranker, rerank_batch
        reranker_model = RERANKER_MODEL
        reranker = load_reranker()

    # Display experimental configuration
    print(f"Evaluation version: {args.version}")
    print(f"Extraction mode: {args.mode}")
    print(f"Retrieval strategy: {args.strategy}")
    print(f"Collection: {collection_name or 'Not used (BM25 only)'}")
    print(f"Stored chunks: {stored_chunks}")
    print(f"Retrieval k: {k}")

    if args.strategy == "hybrid":
        print(f"Candidate k per branch: {args.candidate_k}")
        print(f"RRF constant: {args.rrf_constant}")

    print(f"Reranking enabled: {args.rerank}")

    if args.rerank:
        print(f"Reranker model: {reranker_model}")
        print(f"Rerank candidate k: {retrieval_k}")

    print(f"Evaluation questions: {len(questions)}")

    # Retrieve all questions
    if args.strategy == "dense":

        hits = retrieve(model, collection, questions, retrieval_k)

    elif args.strategy == "sparse":

        hits = retrieve_sparse(bm25, chunks, questions, k=retrieval_k)

    else:

        hits = retrieve_hybrid(
            model,
            collection,
            bm25,
            chunks,
            questions,
            k=retrieval_k,
            candidate_k=args.candidate_k,
            rrf_constant=args.rrf_constant
        )

    # Preserve candidate results for post-reranking analysis.
    original_hits = hits

    if args.rerank:
        hits = rerank_batch(
            reranker,
            questions,
            original_hits,
            k=k
        )

    # Evaluate final top-eight ranking
    records = evaluate_retrieval(question_list, hits)

    # Include experiment metadata
    for record, candidates in zip(records, original_hits):
        record["rerank"] = args.rerank
        record["rerank_k"] = args.rerank_k if args.rerank else None
        record["reranker_model"] = reranker_model
        record["candidate_pages"] = (
            [hit["page"] for hit in candidates] if args.rerank else []
        )
        record["candidate_ids"] = (
            [hit["id"] for hit in candidates] if args.rerank else []
        )
        record["mode"] = args.mode
        record["collection"] = collection_name
        record["k"] = k
        record["strategy"] = args.strategy
        record["candidate_k"] = (
            args.candidate_k if args.strategy == "hybrid" else None
        )
        record["rrf_constant"] = (
            args.rrf_constant if args.strategy == "hybrid" else None
        )

    # Display results
    score_strategy = "reranked" if args.rerank else args.strategy

    print_table(records, score_strategy)
    print_summary(records)
    print_diagnostics(question_list, hits, records, score_strategy)

    # Save results without chunk text
    with open(output_file, "x", encoding="utf-8") as f:
        json.dump(records, f, indent=4, ensure_ascii=False)

    print(f"\nResults saved to {output_file}")