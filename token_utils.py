def count_tokens(text: str, tokenizer) -> int:
    tokens = tokenizer.encode(
        text,
        add_special_tokens=True,
        truncation=False
    )

    return len(tokens)


def enforce_token_limit(
    chunks: list[dict],
    tokenizer,
    max_tokens: int = 256
) -> list[dict]:

    corrected_chunks = []

    content_limit = (
        max_tokens - tokenizer.num_special_tokens_to_add(pair=False)
    )

    if content_limit <= 0:
        raise ValueError("Token budget must allow content tokens")

    for chunk in chunks:

        text = chunk["text"]
        token_count = count_tokens(text, tokenizer)

        # Preserve chunks that already fit
        if token_count <= max_tokens:
            corrected_chunks.append(chunk.copy())

        else:
            # Obtain token offsets
            encoding = tokenizer(
                text,
                add_special_tokens=False,
                return_offsets_mapping=True,
                truncation=False
            )

            offsets = encoding["offset_mapping"]

            end_char = offsets[content_limit - 1][1]

            # Prefer splitting at a newline
            new_chunk_boundary = text.rfind("\n", 0, end_char + 1)

            # Otherwise, split at a space
            if new_chunk_boundary <= 0:
                new_chunk_boundary = text.rfind(" ", 0, end_char + 1)

            # Fall back to the token boundary
            if new_chunk_boundary <= 0:
                new_chunk_boundary = end_char

            # Ensure recursion makes forward progress
            if not 0 < new_chunk_boundary < len(text):
                raise ValueError(
                    f"Unable to split chunk {chunk['id']} safely"
                )

            # Create independent copies
            new_chunks = [chunk.copy(), chunk.copy()]

            new_chunks[0]["text"] = text[:new_chunk_boundary]
            new_chunks[1]["text"] = text[new_chunk_boundary:]

            # Recursively process both subchunks
            new_chunks = enforce_token_limit(
                new_chunks,
                tokenizer,
                max_tokens
            )

            corrected_chunks.extend(new_chunks)

    # Assign unique IDs after all splitting is complete
    for i, chunk in enumerate(corrected_chunks, start=1):
        chunk["id"] = i

    return corrected_chunks