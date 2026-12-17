from chunk_llamaindex import load_documents, tokenize

from transformers import AutoTokenizer

from llama_index.core.node_parser import (
    HierarchicalNodeParser,
    SentenceSplitter,
    get_leaf_nodes,
    get_root_nodes
)

from llama_index.core.storage.docstore import SimpleDocumentStore

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

def main():

    # Initialize tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        EMBEDDING_MODEL
    )

    parent_splitter = SentenceSplitter(
        chunk_size=1024,
        chunk_overlap=0,
        tokenizer=lambda text: tokenize(text, tokenizer)
    )

    leaf_splitter = SentenceSplitter(
        chunk_size=180,
        chunk_overlap=30,
        tokenizer=lambda text: tokenize(text, tokenizer)
    )

    parser = HierarchicalNodeParser.from_defaults(
        node_parser_ids=["parent", "leaf"],
        node_parser_map={
            "parent": parent_splitter,
            "leaf": leaf_splitter
        }
    )

    documents = load_documents("extracted_pages_repaired.json")

    nodes = parser.get_nodes_from_documents([documents[21]])
    docstore = SimpleDocumentStore()
    docstore.add_documents(nodes)
    root_nodes = get_root_nodes(nodes)
    leaf_nodes = get_leaf_nodes(nodes)

    leaf = leaf_nodes[0]

    parent_id = leaf.parent_node.node_id

    parent = docstore.get_node(parent_id)

    print(parent.id_)
    print(parent.metadata)
    print(parent.text)

    # Validate the retrieved parent
    assert parent.id_ == root_nodes[0].id_
    assert parent.text == root_nodes[0].text
    assert parent.metadata == root_nodes[0].metadata

    print("Parent retrieval validation passed.")

    # Save the document store
    docstore.persist(
        persist_path="test_docstore.json"
    )

    # Reload the document store
    loaded_docstore = SimpleDocumentStore.from_persist_path(
        persist_path="test_docstore.json"
    )

    # Retrieve the parent from the reloaded store
    loaded_parent = loaded_docstore.get_node(parent_id)

    # Validate persistence
    assert loaded_parent.id_ == parent.id_
    assert loaded_parent.text == parent.text
    assert loaded_parent.metadata == parent.metadata

    # Verify child relationships were preserved
    assert loaded_parent.child_nodes == parent.child_nodes

    # Retrieve the original leaf from the reloaded store
    loaded_leaf = loaded_docstore.get_node(leaf.id_)

    # Verify its parent relationship was preserved
    assert loaded_leaf.parent_node.node_id == parent_id

    print("Persistence validation passed.")
    print("Parent-child relationship validation passed.")
    print(f"Total stored nodes: {len(loaded_docstore.docs)}")

if __name__ == "__main__":
    main()