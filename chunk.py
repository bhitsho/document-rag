import json
import argparse
import os

from statistics import mean
from sentence_transformers import SentenceTransformer

from config import (
    EXPERIMENTS,
    EMBED_MODEL_NAME,
    CHUNK_SIZE,
    CHUNK_OVERLAP
)

from token_utils import count_tokens, enforce_token_limit


def chunk_text(pages, size, overlap):

    if not 0 <= overlap < size:
        raise ValueError(
            "Overlap must be >= 0 and less than size"
        )

    chunks = []

    for p in pages:

        text = p["text"]
        start = 0

        while start < len(text):

            end = min(start + size, len(text))

            curr_chunk = {
                "id": len(chunks) + 1,
                "page": p["page"],
                "text": text[start:end]
            }

            chunks.append(curr_chunk)

            if end == len(text):
                break

            start = end - overlap

    return chunks


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=list(EXPERIMENTS.keys()),
        default="raw"
    )

    args = parser.parse_args()

    experiment = EXPERIMENTS[args.mode]

    input_json = experiment["pages_file"]
    output_json = experiment["chunks_file"]

    # Prevent accidental overwriting
    if os.path.exists(output_json):
        raise FileExistsError(
            f"{output_json} already exists"
        )

    # Read extracted pages
    with open(input_json, encoding="utf-8") as f:
        pages = json.load(f)

    # Generate character-based chunks
    original_chunks = chunk_text(
        pages,
        size=CHUNK_SIZE,
        overlap=CHUNK_OVERLAP
    )

    if not original_chunks:
        raise ValueError("No chunks generated")

    # Load embedding model and tokenizer
    model = SentenceTransformer(EMBED_MODEL_NAME)

    tokenizer = model.tokenizer
    max_tokens = model.max_seq_length

    # Measure token counts before correction
    original_token_counts = [
        count_tokens(chunk["text"], tokenizer)
        for chunk in original_chunks
    ]

    oversized_before = sum(
        count > max_tokens
        for count in original_token_counts
    )

    # Apply token-aware splitting
    if args.mode != "raw":

        chunks = enforce_token_limit(
            original_chunks,
            tokenizer,
            max_tokens
        )

    else:

        # Preserve original baseline chunking
        chunks = original_chunks

    # Calculate final token counts
    token_counts = [
        count_tokens(chunk["text"], tokenizer)
        for chunk in chunks
    ]

    oversized_after = sum(
        count > max_tokens
        for count in token_counts
    )

    # Validate unique IDs
    ids = [chunk["id"] for chunk in chunks]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate chunk IDs detected")

    # Validate token compliance
    if oversized_after:
        raise ValueError(
            f"{oversized_after} chunks exceed the token limit"
        )

    # Validate text preservation during splitting
    original_text = "".join(
        chunk["text"] for chunk in original_chunks
    )

    corrected_text = "".join(
        chunk["text"] for chunk in chunks
    )

    if original_text != corrected_text:
        raise ValueError("Text lost or modified during splitting")

    # Save validated chunks
    with open(output_json, "x", encoding="utf-8") as f:
        json.dump(
            chunks,
            f,
            indent=4,
            ensure_ascii=False
        )

    # Display configuration
    print("\n========== CONFIGURATION ==========")

    print(f"Extraction mode: {args.mode}")
    print(f"Input file: {input_json}")
    print(f"Output file: {output_json}")
    print(f"Chunk size: {CHUNK_SIZE}")
    print(f"Chunk overlap: {CHUNK_OVERLAP}")
    print(f"Embedding model: {EMBED_MODEL_NAME}")
    print(f"Token limit: {max_tokens}")

    # Display token statistics
    print("\n========== TOKEN STATISTICS ==========")

    print(f"Original chunks: {len(original_chunks)}")
    print(f"Final chunks: {len(chunks)}")

    print(
        f"Additional chunks: "
        f"{len(chunks) - len(original_chunks)}"
    )

    print(
        f"Maximum tokens before splitting: "
        f"{max(original_token_counts)}"
    )

    print(f"Oversized chunks before: {oversized_before}")
    print(f"Oversized chunks after: {oversized_after}")
    print(f"Maximum final tokens: {max(token_counts)}")
    print(f"Mean final tokens: {mean(token_counts):.2f}")

    # Display character statistics
    lengths = [
        len(chunk["text"]) for chunk in chunks
    ]

    short_count = sum(
        length < 200 for length in lengths
    )

    print("\n========== CHARACTER STATISTICS ==========")

    print(f"Total chunks: {len(chunks)}")
    print(f"Minimum chunk length: {min(lengths)}")
    print(f"Mean chunk length: {mean(lengths):.2f}")
    print(f"Maximum chunk length: {max(lengths)}")
    print(f"Chunks below 200 characters: {short_count}")

    print(
        f"Percentage of short chunks: "
        f"{short_count / len(lengths) * 100:.2f}%"
    )

    print("\nAll validation checks passed.")
    print(f"Chunks saved to {output_json}")


if __name__ == "__main__":
    main()