import json
import os
from statistics import mean

from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter
from transformers import AutoTokenizer


EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 180
CHUNK_OVERLAP = 30
TOKEN_LIMIT = 256

INPUT_FILE = "extracted_pages_repaired.json"
OUTPUT_FILE = "chunks_sentence_safe.json"

EXPECTED_PAGES = 45


def load_documents(filename: str) -> list[Document]:

    with open(filename, encoding="utf-8") as f:
        pages = json.load(f)

    documents = []

    for page in pages:

        document = Document(
            text=page["text"],
            metadata={"page": page["page"]},
            id_=f"page_{page['page']}"
        )

        documents.append(document)

    return documents


def tokenize(text: str, tokenizer) -> list[int]:

    return tokenizer.encode(
        text,
        add_special_tokens=False,
        truncation=False
    )


def count_tokens(text: str, tokenizer) -> int:

    return len(
        tokenizer.encode(
            text,
            add_special_tokens=True,
            truncation=False
        )
    )


def nodes_to_chunks(nodes) -> list[dict]:

    chunks = []

    for i, node in enumerate(nodes, start=1):

        chunk = {
            "id": i,
            "page": node.metadata["page"],
            "text": node.text
        }

        chunks.append(chunk)

    return chunks


def validate_chunks(chunks: list[dict], tokenizer) -> None:

    if not chunks:
        raise ValueError("No chunks generated")

    represented_pages = set()

    for expected_id, chunk in enumerate(chunks, start=1):

        # Validate sequential IDs
        if chunk["id"] != expected_id:
            raise ValueError(
                f"Invalid chunk ID: {chunk['id']}. "
                f"Expected {expected_id}"
            )

        # Validate non-empty text
        if not chunk["text"].strip():
            raise ValueError(
                f"Chunk {chunk['id']} contains empty text"
            )

        # Validate page number
        if not 1 <= chunk["page"] <= EXPECTED_PAGES:
            raise ValueError(
                f"Invalid page number in chunk {chunk['id']}"
            )

        represented_pages.add(chunk["page"])

        # Validate token limit
        token_count = count_tokens(chunk["text"], tokenizer)

        if token_count > TOKEN_LIMIT:
            raise ValueError(
                f"Chunk {chunk['id']} exceeds token limit: "
                f"{token_count}/{TOKEN_LIMIT}"
            )

    # Verify that all expected pages are represented
    expected_pages = set(range(1, EXPECTED_PAGES + 1))

    missing_pages = expected_pages - represented_pages

    if missing_pages:
        raise ValueError(
            f"Missing pages: {sorted(missing_pages)}"
        )


def print_statistics(chunks: list[dict], tokenizer) -> None:

    token_lengths = [
        count_tokens(chunk["text"], tokenizer)
        for chunk in chunks
    ]

    character_lengths = [
        len(chunk["text"])
        for chunk in chunks
    ]

    oversized_count = sum(
        length > TOKEN_LIMIT
        for length in token_lengths
    )

    short_count = sum(
        length < 200
        for length in character_lengths
    )

    print("\n========== TOKEN STATISTICS ==========")

    print(f"Total chunks: {len(chunks)}")
    print(f"Minimum tokens: {min(token_lengths)}")
    print(f"Maximum tokens: {max(token_lengths)}")
    print(f"Mean tokens: {mean(token_lengths):.2f}")
    print(f"Oversized chunks: {oversized_count}")

    print("\n========== CHARACTER STATISTICS ==========")

    print(f"Minimum characters: {min(character_lengths)}")
    print(f"Maximum characters: {max(character_lengths)}")
    print(f"Mean characters: {mean(character_lengths):.2f}")
    print(f"Chunks below 200 characters: {short_count}")

    print(
        f"Percentage of short chunks: "
        f"{short_count / len(chunks) * 100:.2f}%"
    )


def main():

    # Prevent accidental overwriting
    if os.path.exists(OUTPUT_FILE):
        raise FileExistsError(
            f"{OUTPUT_FILE} already exists"
        )

    print("========== CONFIGURATION ==========")

    print(f"Input file: {INPUT_FILE}")
    print(f"Output file: {OUTPUT_FILE}")
    print(f"Embedding model: {EMBEDDING_MODEL}")
    print(f"Chunk size: {CHUNK_SIZE} tokens")
    print(f"Chunk overlap: {CHUNK_OVERLAP} tokens")
    print(f"Token limit: {TOKEN_LIMIT}")

    # Initialize tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        EMBEDDING_MODEL
    )

    # Initialize sentence splitter
    splitter = SentenceSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        tokenizer=lambda text: tokenize(text, tokenizer)
    )

    # Load documents
    documents = load_documents(INPUT_FILE)

    print(f"\nDocuments loaded: {len(documents)}")

    # Generate nodes
    nodes = splitter.get_nodes_from_documents(documents)

    print(f"Nodes generated: {len(nodes)}")

    # Convert nodes to existing chunk format
    chunks = nodes_to_chunks(nodes)

    # Validate chunks
    validate_chunks(chunks, tokenizer)

    # Display statistics
    print_statistics(chunks, tokenizer)

    print("\nAll validation checks passed.")

    # Save validated chunks
    with open(OUTPUT_FILE, "x", encoding="utf-8") as f:
        json.dump(
            chunks,
            f,
            indent=4,
            ensure_ascii=False
        )

    print(f"Chunks saved to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()