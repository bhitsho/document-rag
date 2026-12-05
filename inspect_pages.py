import json

with open("extracted_pages.json", encoding="utf-8") as f:
    pages = json.load(f)

for p in pages:
    if p["page"] is 8:
        print(f"--- page {p['page']} ---")
        print(p["text"])