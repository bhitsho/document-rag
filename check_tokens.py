# from sentence_transformers import SentenceTransformer
# import json

# model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
# max_tokens = model.max_seq_length

# with open("chunks_processed.json", "r", encoding="utf-8") as f:
#     chunks = json.load(f)

# # for chunk in chunks:
# #     # Encode with truncation=False so you get the true full length
# #     token_ids = model.tokenizer.encode(chunk["text"], truncation=False, add_special_tokens=True)
# #     token_count = len(token_ids)
    
# #     fits = token_count <= max_tokens
# #     print(f"{chunk["id"]}: {token_count}/{max_tokens} tokens | Fits: {fits}")

# chunk_98=chunks[97]["text"]
# chunk_103=chunks[102]["text"]

# print(chunk_98[500:547])


# # from token_utils import count_tokens

# # print(count_tokens(chunk_98, model.tokenizer))

# # encoding = model.tokenizer(
# #     chunk_98,
# #     add_special_tokens=False,
# #     return_offsets_mapping=True,
# #     truncation=False
# # )
# # offsets=(encoding["offset_mapping"])
# # print (offsets)
# # print(offsets[254 - 1][1])

import json
from sentence_transformers import SentenceTransformer
from token_utils import enforce_token_limit, count_tokens

model = SentenceTransformer("all-MiniLM-L6-v2")
tokenizer = model.tokenizer

with open("chunks_processed.json", encoding="utf-8") as f:
    chunks = json.load(f)

corrected = enforce_token_limit(
    chunks,
    tokenizer,
    model.max_seq_length
)

lengths = [
    count_tokens(chunk["text"], tokenizer)
    for chunk in corrected
]

print(f"Original chunks: {len(chunks)}")
print(f"Corrected chunks: {len(corrected)}")
print(f"Maximum tokens: {max(lengths)}")
print(f"Oversized chunks: {sum(n > model.max_seq_length for n in lengths)}")

# Verify unique IDs
ids = [chunk["id"] for chunk in corrected]
assert len(ids) == len(set(ids))

# Verify token limits
assert all(n <= model.max_seq_length for n in lengths)

# Verify that no text was lost or reordered
assert "".join(c["text"] for c in chunks) == "".join(
    c["text"] for c in corrected
)

print("All validation checks passed.")

output_file = "chunks_processed_safe.json"

with open(output_file, "x", encoding="utf-8") as f:
    json.dump(corrected, f, indent=4, ensure_ascii=False)

print(f"Saved {len(corrected)} chunks to {output_file}")