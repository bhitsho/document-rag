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

def expand_adjacent_pages(
    context_hits: list[dict],
    page_lookup: dict[int, str],
    radius: int = 1
) -> list[dict]:

    if radius < 0:
        raise ValueError("radius must be non-negative")

    # Identify pages already available in their entirety
    complete_pages = {
        hit["page"]
        for hit in context_hits
        if hit.get("source") in ("parent_page", "adjacent_page")
    }

    # Identify neighboring pages to expand
    adjacent_pages = []
    seen_neighbors = set()

    for hit in context_hits:

        if hit.get("source") != "parent_page":
            continue

        page = hit["page"]

        for neighbor in range(page - radius, page + radius + 1):

            if neighbor == page:
                continue

            if neighbor not in page_lookup:
                continue

            if neighbor in complete_pages:
                continue

            if neighbor in seen_neighbors:
                continue

            adjacent_pages.append(neighbor)
            seen_neighbors.add(neighbor)

    expanded_hits = []
    added_pages = set()

    # Replace existing partial chunks with complete adjacent pages
    for hit in context_hits:

        page = hit["page"]

        if page in seen_neighbors:

            if page in added_pages:
                continue

            expanded_hits.append({
                "page": page,
                "text": page_lookup[page],
                "distance": None,
                "source": "adjacent_page"
            })

            added_pages.add(page)

        else:
            expanded_hits.append(hit.copy())

    # Append neighboring pages not previously represented
    for page in adjacent_pages:

        if page in added_pages:
            continue

        expanded_hits.append({
            "page": page,
            "text": page_lookup[page],
            "distance": None,
            "source": "adjacent_page"
        })

        added_pages.add(page)

    return expanded_hits

if __name__ == "__main__":

    context_hits = [
        {"page": 22, "text": "Full page 22", "source": "parent_page"},
        {"page": 21, "text": "Partial chunk A"},
        {"page": 21, "text": "Partial chunk B"},
        {"page": 33, "text": "Unrelated chunk"}
    ]

    page_lookup = {
        21: "Full page 21",
        22: "Full page 22",
        23: "Full page 23",
        33: "Full page 33"
    }

    expanded = expand_adjacent_pages(context_hits, page_lookup)

    for hit in expanded:
        print(hit["page"], hit["text"], hit.get("source"))