from sentence_transformers import SentenceTransformer
import json

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
max_tokens = model.max_seq_length

with open("chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)

for chunk in chunks:
    # Encode with truncation=False so you get the true full length
    token_ids = model.tokenizer.encode(chunk["text"], truncation=False, add_special_tokens=True)
    token_count = len(token_ids)
    
    fits = token_count <= max_tokens
    print(f"{chunk["id"]}: {token_count}/{max_tokens} tokens | Fits: {fits}")