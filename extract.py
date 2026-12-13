import json
import pymupdf
import os
import argparse

from dotenv import load_dotenv
from preprocess import preprocess_prose
from extract_utils import (
    is_table_block,
    is_equation_block,
    is_heading_block
)

load_dotenv()

PDF_PATH = os.getenv("PDF_PATH")
START_PAGE = 13


def extract_processed_page(page: pymupdf.Page) -> str:
    tables = page.find_tables()
    table_bboxes = [table.bbox for table in tables.tables]

    data = page.get_text("dict", sort=True)
    processed_blocks = []

    for block in data["blocks"]:

        if block["type"] != 0:
            continue

        lines = []

        for line in block["lines"]:
            line_text = "".join(
                span["text"] for span in line["spans"]
            )
            lines.append(line_text)

        block_text = "\n".join(lines)

        if not block_text.strip():
            continue

        if (
            is_table_block(block["bbox"], table_bboxes)
            or is_equation_block(block_text)
            or is_heading_block(block)
        ):
            processed_blocks.append(block_text)

        else:
            processed_blocks.append(preprocess_prose(block_text))

    return "\n\n".join(processed_blocks)


def extract_pdf(filename: str, mode: str = "raw") -> list[dict]:
    pages_data = []

    with pymupdf.open(filename) as doc:

        for page_num, page in enumerate(
            doc[START_PAGE - 1:], start=1
        ):

            if mode == "raw":
                text = page.get_text("text", sort=True)

            elif mode == "processed":
                text = extract_processed_page(page)

            else:
                raise ValueError(f"Invalid extraction mode: {mode}")

            pages_data.append({
                "page": page_num,
                "text": text
            })

    return pages_data


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["raw", "processed"],
        default="raw"
    )

    args = parser.parse_args()

    if not PDF_PATH:
        raise ValueError("PDF_PATH environment variable is not set")

    output_json = (
        "extracted_pages.json"
        if args.mode == "raw"
        else "extracted_pages_processed.json"
    )

    if os.path.exists(output_json):
        raise FileExistsError(f"{output_json} already exists")

    pages_data = extract_pdf(PDF_PATH, args.mode)

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(pages_data, f, indent=4, ensure_ascii=False)

    print(f"Extraction mode: {args.mode}")
    print(f"Saved {len(pages_data)} pages to {output_json}")


if __name__ == "__main__":
    main()