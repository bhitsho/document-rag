import os
import pymupdf
from dotenv import load_dotenv
from table_utils import merge_continuation_rows,serialize_table
load_dotenv()

PDF_PATH = os.getenv("PDF_PATH")
if not PDF_PATH:
    raise ValueError("PDF_PATH environment variable is not set")
filename = PDF_PATH

# with pymupdf.open(filename) as doc:
#     tables = []
#     # Skip the first 12 PDF pages containing front matter.
#     # Printed page number = PDF page number - 12.
#     for page in doc[12:]:
#         page_tables = page.find_tables()

#         for table in page_tables.tables:
#             tables.append({
#                 "page": page.number + 1 - 12,
#                 "rows": table.extract()
#             })

# for table in tables:
#     original = table["rows"]
#     corrected = merge_continuation_rows(original)
#     serialized = serialize_table(corrected)

#     print(f"\n========== PAGE {table['page']} ==========")
#     print(f"Original rows: {len(original)}")
#     print(f"Corrected rows: {len(corrected)}")
#     print(f"Columns: {len(original[0]) if original else 0}")
#     print("\nSerialized text:")
#     print(serialized)

# print(f"\nTotal tables detected: {len(tables)}")

from extract import extract_processed_page

with pymupdf.open(filename) as doc:
    page = doc[33]  # Printed page 22

    original = page.get_text("text")
    processed = extract_processed_page(page)

    print("========== ORIGINAL ==========")
    print(original)

    print("========== PROCESSED ==========")
    print(processed)

    print(f"Original length: {len(original)}")
    print(f"Processed length: {len(processed)}")



