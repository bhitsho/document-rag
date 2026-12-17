import argparse
import sys

import chromadb

from llama_index.core import (
    StorageContext,
    load_index_from_storage
)

from llama_index.core.retrievers import AutoMergingRetriever
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

from index_hierarchy import (
    EMBEDDING_MODEL,
    TOKEN_LIMIT,
    DB_PATH,
    COLLECTION_NAME,
    PERSIST_DIR
)


DEFAULT_K = 8
DEFAULT_THRESHOLD = 0.5


def load_hierarchical_index():

    client = chromadb.PersistentClient(path=DB_PATH)

    collection = client.get_collection(
        name=COLLECTION_NAME,
        embedding_function=None
    )

    vector_store = ChromaVectorStore(
        chroma_collection=collection
    )

    storage_context = StorageContext.from_defaults(
        persist_dir=PERSIST_DIR,
        vector_store=vector_store
    )

    embed_model = HuggingFaceEmbedding(
        model_name=EMBEDDING_MODEL,
        max_length=TOKEN_LIMIT,
        normalize=True
    )

    index = load_index_from_storage(
        storage_context,
        embed_model=embed_model
    )

    return index, storage_context


def print_results(results, title):

    print(f"\n========== {title} ==========")
    print(f"Total results: {len(results)}")

    parent_count = 0
    leaf_count = 0

    for rank, result in enumerate(results, start=1):

        node = result.node

        if node.child_nodes:
            node_type = "parent"
            parent_count += 1
        else:
            node_type = "leaf"
            leaf_count += 1

        print(f"\n--- Rank {rank} ---")

        print(f"Node ID: {node.id_}")
        print(f"Page: {node.metadata['page']}")
        print(f"Node type: {node_type}")

        if result.score is not None:
            print(f"Score: {result.score:.4f}")
        else:
            print("Score: None")

        print(f"Characters: {len(node.text)}")

        if node_type == "parent":
            print(f"Children: {len(node.child_nodes)}")

        print(f"Text preview: {node.text[:150]}")

    total_characters = sum(
        len(result.node.text)
        for result in results
    )

    print(f"\nParent nodes: {parent_count}")
    print(f"Leaf nodes: {leaf_count}")
    print(f"Total context characters: {total_characters}")

def nodes_to_hits(results) -> list[dict]:

    hits = []

    for result in results:

        node = result.node

        hits.append({
            "id": node.id_,
            "page": node.metadata["page"],
            "text": node.text,
            "score": result.score,
            "source": (
                "parent_node" if node.child_nodes
                else "leaf_node"
            )
        })

    return hits

def load_hierarchical_retrievers(
    k: int = DEFAULT_K,
    threshold: float = DEFAULT_THRESHOLD,
    verbose: bool = False
):

    if k <= 0:
        raise ValueError("k must be greater than zero")

    if not 0 <= threshold <= 1:
        raise ValueError("Invalid merge threshold")

    index, storage_context = load_hierarchical_index()

    vector_retriever = index.as_retriever(
        similarity_top_k=k
    )

    merging_retriever = AutoMergingRetriever(
        vector_retriever,
        storage_context,
        simple_ratio_thresh=threshold,
        verbose=verbose
    )

    return vector_retriever, merging_retriever


def main():

    sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "question",
        help="Question about the project report"
    )

    parser.add_argument(
        "--k",
        type=int,
        default=DEFAULT_K,
        help="Number of leaf nodes to retrieve"
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help="Child coverage threshold for merging"
    )

    args = parser.parse_args()

    # Validate arguments
    if args.k <= 0:
        parser.error("--k must be greater than zero")

    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1")

    print("========== CONFIGURATION ==========")

    print(f"Collection: {COLLECTION_NAME}")
    print(f"Embedding model: {EMBEDDING_MODEL}")
    print(f"Retrieval k: {args.k}")
    print(f"Merge threshold: {args.threshold}")
    print(f"Question: {args.question}")

    # Load persisted hierarchical index

    vector_retriever, merging_retriever = load_hierarchical_retrievers(
        k=args.k,
        threshold=args.threshold,
        verbose=True
    )

    # Retrieve original leaf nodes
    original_results = vector_retriever.retrieve(
        args.question
    )

    # Retrieve expanded context through auto-merging
    merged_results = merging_retriever.retrieve(
        args.question
    )

    hits = nodes_to_hits(merged_results)

    print("\n========== CONVERTED HITS ==========")

    for hit in hits:
        print({
            "id": hit["id"],
            "page": hit["page"],
            "score": hit["score"],
            "source": hit["source"],
            "characters": len(hit["text"])
        })

    # Display both retrieval results
    print_results(
        original_results,
        "ORIGINAL RETRIEVAL"
    )

    print_results(
        merged_results,
        "AUTO-MERGED RETRIEVAL"
    )

    # Compare context lengths
    original_characters = sum(
        len(result.node.text)
        for result in original_results
    )

    merged_characters = sum(
        len(result.node.text)
        for result in merged_results
    )

    print("\n========== COMPARISON ==========")

    print(f"Original results: {len(original_results)}")
    print(f"Merged results: {len(merged_results)}")

    print(f"Original characters: {original_characters}")
    print(f"Merged characters: {merged_characters}")

    print(
        f"Character difference: "
        f"{merged_characters - original_characters}"
    )

    if original_characters > 0:

        percentage_change = (
            (merged_characters - original_characters)
            / original_characters
            * 100
        )

        print(f"Context size change: {percentage_change:.2f}%")


if __name__ == "__main__":
    main()