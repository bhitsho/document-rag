from pathlib import Path

import chromadb
from transformers import AutoTokenizer

from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.node_parser import (
    HierarchicalNodeParser,
    SentenceSplitter,
    get_leaf_nodes,
    get_root_nodes
)
from llama_index.core.storage.docstore import SimpleDocumentStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

from chunk_llamaindex import load_documents, tokenize, count_tokens


EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

INPUT_FILE = "extracted_pages_repaired.json"
DB_PATH = "./chroma_db"
COLLECTION_NAME = "report_chunks_hierarchical"
PERSIST_DIR = "./storage_hierarchical"

PARENT_CHUNK_SIZE = 1024
PARENT_OVERLAP = 0

LEAF_CHUNK_SIZE = 180
LEAF_OVERLAP = 30

TOKEN_LIMIT = 256
EXPECTED_PAGES = 45


def build_hierarchical_parser(tokenizer):

    parent_splitter = SentenceSplitter(
        chunk_size=PARENT_CHUNK_SIZE,
        chunk_overlap=PARENT_OVERLAP,
        tokenizer=lambda text: tokenize(text, tokenizer)
    )

    leaf_splitter = SentenceSplitter(
        chunk_size=LEAF_CHUNK_SIZE,
        chunk_overlap=LEAF_OVERLAP,
        tokenizer=lambda text: tokenize(text, tokenizer)
    )

    parser = HierarchicalNodeParser.from_defaults(
        node_parser_ids=["parent", "leaf"],
        node_parser_map={
            "parent": parent_splitter,
            "leaf": leaf_splitter
        }
    )

    return parser


def validate_hierarchy(nodes, root_nodes, leaf_nodes, tokenizer):

    if not nodes:
        raise ValueError("No hierarchical nodes generated")

    if not root_nodes or not leaf_nodes:
        raise ValueError("Missing root or leaf nodes")

    if len(nodes) != len(root_nodes) + len(leaf_nodes):
        raise ValueError("Invalid two-level hierarchy")

    # Create an efficient node lookup
    node_lookup = {
        node.id_: node for node in nodes
    }

    # Validate unique node IDs
    if len(node_lookup) != len(nodes):
        raise ValueError("Duplicate node IDs detected")

    represented_pages = set()

    # Validate root nodes
    for root in root_nodes:

        if root.parent_node is not None:
            raise ValueError(
                f"Root node {root.id_} has a parent"
            )

        if not root.child_nodes:
            raise ValueError(
                f"Root node {root.id_} has no children"
            )

        for child in root.child_nodes:

            if child.node_id not in node_lookup:
                raise ValueError(
                    f"Missing child node: {child.node_id}"
                )

    # Validate leaf nodes
    for leaf in leaf_nodes:

        if not leaf.text.strip():
            raise ValueError(
                f"Leaf node {leaf.id_} contains empty text"
            )

        if leaf.child_nodes:
            raise ValueError(
                f"Leaf node {leaf.id_} has children"
            )

        if leaf.parent_node is None:
            raise ValueError(
                f"Leaf node {leaf.id_} has no parent"
            )

        parent_id = leaf.parent_node.node_id

        if parent_id not in node_lookup:
            raise ValueError(
                f"Missing parent: {parent_id}"
            )

        parent = node_lookup[parent_id]

        # Verify bidirectional relationship
        child_ids = {
            child.node_id
            for child in (parent.child_nodes or [])
        }

        if leaf.id_ not in child_ids:
            raise ValueError(
                f"Parent does not reference leaf {leaf.id_}"
            )

        # Validate page metadata
        page = leaf.metadata["page"]

        if not 1 <= page <= EXPECTED_PAGES:
            raise ValueError(f"Invalid page number: {page}")

        if page != parent.metadata["page"]:
            raise ValueError(
                f"Page metadata mismatch for leaf {leaf.id_}"
            )

        represented_pages.add(page)

        # Validate embedding token limit
        token_count = count_tokens(leaf.text, tokenizer)

        if token_count > TOKEN_LIMIT:
            raise ValueError(
                f"Leaf {leaf.id_} exceeds token limit: "
                f"{token_count}/{TOKEN_LIMIT}"
            )

    # Validate document coverage
    expected_pages = set(range(1, EXPECTED_PAGES + 1))

    missing_pages = expected_pages - represented_pages

    if missing_pages:
        raise ValueError(
            f"Missing pages: {sorted(missing_pages)}"
        )

    print("All hierarchy validation checks passed.")


def main():

    # Prevent overwriting existing storage
    if Path(PERSIST_DIR).exists():
        raise FileExistsError(
            f"{PERSIST_DIR} already exists"
        )

    client = chromadb.PersistentClient(path=DB_PATH)

    existing_collections = {
        collection if isinstance(collection, str)
        else collection.name
        for collection in client.list_collections()
    }

    if COLLECTION_NAME in existing_collections:
        raise ValueError(
            f"Collection {COLLECTION_NAME} already exists"
        )

    print("========== CONFIGURATION ==========")

    print(f"Input file: {INPUT_FILE}")
    print(f"Embedding model: {EMBEDDING_MODEL}")
    print(f"Database path: {DB_PATH}")
    print(f"Collection name: {COLLECTION_NAME}")
    print(f"Persistence directory: {PERSIST_DIR}")
    print(f"Parent chunk size: {PARENT_CHUNK_SIZE}")
    print(f"Parent overlap: {PARENT_OVERLAP}")
    print(f"Leaf chunk size: {LEAF_CHUNK_SIZE}")
    print(f"Leaf overlap: {LEAF_OVERLAP}")
    print(f"Embedding token limit: {TOKEN_LIMIT}")

    # Initialize tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        EMBEDDING_MODEL
    )

    # Build hierarchical parser
    parser = build_hierarchical_parser(tokenizer)

    # Load source documents
    documents = load_documents(INPUT_FILE)

    if len(documents) != EXPECTED_PAGES:
        raise ValueError(
            f"Expected {EXPECTED_PAGES} documents, "
            f"got {len(documents)}"
        )

    # Generate hierarchical nodes
    nodes = parser.get_nodes_from_documents(
        documents,
        show_progress=True
    )

    # Separate hierarchy levels
    root_nodes = get_root_nodes(nodes)
    leaf_nodes = get_leaf_nodes(nodes)

    print("\n========== HIERARCHY STATISTICS ==========")

    print(f"Documents: {len(documents)}")
    print(f"Total nodes: {len(nodes)}")
    print(f"Root nodes: {len(root_nodes)}")
    print(f"Leaf nodes: {len(leaf_nodes)}")

    # Validate hierarchy
    validate_hierarchy(
        nodes,
        root_nodes,
        leaf_nodes,
        tokenizer
    )

    # Print token statistics
    root_token_counts = [
        count_tokens(node.text, tokenizer)
        for node in root_nodes
    ]

    leaf_token_counts = [
        count_tokens(node.text, tokenizer)
        for node in leaf_nodes
    ]

    print(f"Maximum root tokens: {max(root_token_counts)}")
    print(f"Maximum leaf tokens: {max(leaf_token_counts)}")

    # Exclude metadata from embedding inputs
    # to maintain compatibility with earlier experiments
    for node in leaf_nodes:

        node.excluded_embed_metadata_keys = list(
            node.metadata.keys()
        )

    # Initialize document store with ALL nodes
    docstore = SimpleDocumentStore()
    docstore.add_documents(nodes)

    if len(docstore.docs) != len(nodes):
        raise ValueError("Document store node count mismatch")

    # Initialize embedding model
    embed_model = HuggingFaceEmbedding(
        model_name=EMBEDDING_MODEL,
        max_length=TOKEN_LIMIT,
        normalize=True
    )

    # Create a separate ChromaDB collection
    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
        embedding_function=None
    )

    # Connect ChromaDB to LlamaIndex
    vector_store = ChromaVectorStore(
        chroma_collection=collection
    )

    # Combine the two storage systems
    storage_context = StorageContext.from_defaults(
        docstore=docstore,
        vector_store=vector_store
    )

    # Embed and index ONLY leaf nodes
    index = VectorStoreIndex(
        leaf_nodes,
        storage_context=storage_context,
        embed_model=embed_model,
        show_progress=True
    )

    # Verify stored vector count
    if collection.count() != len(leaf_nodes):
        raise ValueError("Stored vector count mismatch")

    # Persist LlamaIndex storage
    index.storage_context.persist(
        persist_dir=PERSIST_DIR
    )

    print("\n========== INDEX STATISTICS ==========")

    print(f"Docstore nodes: {len(docstore.docs)}")
    print(f"Stored vectors: {collection.count()}")
    print(f"Collection: {COLLECTION_NAME}")
    print(f"Storage directory: {PERSIST_DIR}")

    print("\nHierarchical index built successfully.")


if __name__ == "__main__":
    main()