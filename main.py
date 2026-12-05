import json
import pymupdf
import os
from dotenv import load_dotenv

load_dotenv()  # Reads the .env file

PDF_PATH = os.getenv("PDF_PATH")

filename = PDF_PATH
output_json = "extracted_pages.json"

pages_data = []

start_page = 13
with pymupdf.open(filename) as doc:
    for page_num, page in enumerate(doc[start_page-1:], start=1):
        pages_data.append({
            "page": page_num,
            "text": page.get_text("text", sort=True)  # sort=True keeps reading order clean
        })

with open(output_json, "w", encoding="utf-8") as f:
    json.dump(pages_data, f, indent=4, ensure_ascii=False)

print(f"Saved {len(pages_data)} pages to {output_json}")
