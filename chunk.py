import json
from statistics import mean


def chunk_text(pages, size, overlap):
    if not 0 <= overlap < size:
        raise ValueError("Overlap must be >= 0 and less than size")

    chunks = []

    for p in pages:
        text = p['text']
        start = 0

        while start < len(text):
            end = min(start + size, len(text))

            curr_chunk = {
                'id': len(chunks) + 1,
                'page': p['page'],
                'text': text[start:end]
            }

            chunks.append(curr_chunk)

            if end == len(text):
                break

            start = end - overlap

    return chunks


if __name__ == "__main__":

    # Read extracted pages
    with open("extracted_pages.json", encoding="utf-8") as f:
        pages = json.load(f)

    # Generate chunks
    chunks = chunk_text(pages, size=800, overlap=120)

    # Write chunks to JSON
    with open("chunks.json", "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=4, ensure_ascii=False)

    print(f"Successfully generated {len(chunks)} chunks.")
    

    lengths = [len(chunk['text']) for chunk in chunks]

    if lengths:
        print(f"Total chunks: {len(chunks)}")
        print(f"Minimum chunk length: {min(lengths)}")
        print(f"Mean chunk length: {mean(lengths):.2f}")
        print(f"Maximum chunk length: {max(lengths)}")

        short_count = sum(1 for l in lengths if l < 200)

        print(f"Chunks below 200 characters: {short_count}")
        print(f"Percentage of short chunks: {short_count / len(lengths) * 100:.2f}%")
        
    else:
        print("No chunks generated.")
