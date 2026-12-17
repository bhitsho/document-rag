import json

def load_page_lookup(filename: str) -> dict[int, str]:
    with open(filename, encoding="utf-8") as f:
        pages = json.load(f)
    
    documents = {}
    
    for page in pages:
        documents[page["page"]]=page["text"]

    return documents

def expand_parent_pages(
    hits: list[dict],
    page_lookup: dict[int, str],
    top_n: int = 3
) -> list[dict]:

    if top_n < 0:
        raise ValueError("top_n must be non-negative")

    pages_to_expand = {
        hit["page"] for hit in hits[:top_n]
    }

    expanded_pages = set()
    expanded_hits = []

    for hit in hits:

        page = hit["page"]

        if page in pages_to_expand and page in page_lookup:

            # Skip chunks whose parent page has already been added
            if page in expanded_pages:
                continue

            # Replace the retrieved chunk with its complete parent page
            expanded_hits.append({
                "page": page,
                "text": page_lookup[page],
                "distance": None,
                "source": "parent_page"
            })

            expanded_pages.add(page)

        else:
            # Preserve original chunks that aren't being expanded
            expanded_hits.append(hit.copy())

    return expanded_hits

if __name__ == "__main__":
    pages = load_page_lookup("extracted_pages_repaired.json")

    hits = [
        {"page": 22, "text": "Chunk A", "distance": 0.50},
        {"page": 33, "text": "Chunk B", "distance": 0.51},
        {"page": 22, "text": "Chunk C", "distance": 0.53},
        {"page": 41, "text": "Chunk D", "distance": 0.56},
        {"page": 45, "text": "Chunk E", "distance": 0.59}
    ]

    expanded = expand_parent_pages(hits, pages)

    for hit in expanded:
        print(
            f"Page: {hit['page']} | "
            f"Source: {hit.get('source', 'retrieved')} | "
            f"Characters: {len(hit['text'])}"
        )