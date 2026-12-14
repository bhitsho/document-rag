import json
import pymupdf
import os
import argparse

from dotenv import load_dotenv
from config import EXPERIMENTS
from preprocess import preprocess_prose
from extract_utils import (
    is_equation_block,
    is_heading_block,
    get_table_index
)

from table_utils import (
    merge_continuation_rows,
    serialize_table,
    repair_table
)

load_dotenv()

PDF_PATH = os.getenv("PDF_PATH")

# Report content begins on PDF page 13.
# Report page numbering starts from 1.
START_PAGE = 13


def extract_processed_page(
    page: pymupdf.Page,
    serialize_tables: bool = False,
    repair_tables: bool = False
) -> str:

    tables = page.find_tables()
    table_bboxes = [table.bbox for table in tables.tables]

    data = page.get_text("dict", sort=True)

    processed_blocks = []
    serialized_tables = set()
    failed_tables = set()

    for block in data["blocks"]:

        if block["type"] != 0:
            continue

        # Reconstruct block text
        lines = []

        for line in block["lines"]:

            line_text = "".join(
                span["text"] for span in line["spans"]
            )

            lines.append(line_text)

        block_text = "\n".join(lines)

        if not block_text.strip():
            continue

        # Identify whether the block belongs to a table
        table_index = get_table_index(
            block["bbox"], table_bboxes
        )

        # Handle table blocks
        if table_index is not None:

            # Preserve raw tables for Experiment 2A
            if not serialize_tables:
                processed_blocks.append(block_text)
                continue

            # Skip blocks of already serialized tables
            if table_index in serialized_tables:
                continue

            # Preserve raw blocks if serialization failed
            if table_index in failed_tables:
                processed_blocks.append(block_text)
                continue

            # Extract raw table rows
            rows = tables.tables[table_index].extract()

            # Repair complex table structures for Experiment 2C
            if repair_tables:
                rows = repair_table(rows)

            # Merge continuation rows
            corrected_rows = merge_continuation_rows(rows)

            # Serialize the corrected table
            serialized_text = serialize_table(corrected_rows)

            if serialized_text.strip():

                processed_blocks.append(serialized_text)
                serialized_tables.add(table_index)

            else:

                failed_tables.add(table_index)
                processed_blocks.append(block_text)

        # Preserve equations and headings
        elif (
            is_equation_block(block_text)
            or is_heading_block(block)
        ):

            processed_blocks.append(block_text)

        # Preprocess prose
        else:

            processed_blocks.append(
                preprocess_prose(block_text)
            )

    return "\n\n".join(processed_blocks)


def extract_pdf(
    filename: str,
    mode: str = "raw"
) -> list[dict]:

    pages_data = []

    with pymupdf.open(filename) as doc:

        for page_num, page in enumerate(
            doc[START_PAGE - 1:], start=1
        ):

            # Original baseline
            if mode == "raw":
                text = page.get_text("text", sort=True)

            # Experiment 2A
            elif mode == "processed":
                text = extract_processed_page(page)

            # Experiment 2B
            elif mode == "serialized":
                text = extract_processed_page(
                    page,
                    serialize_tables=True
                )

            # Experiment 2C
            elif mode == "repaired":
                text = extract_processed_page(
                    page,
                    serialize_tables=True,
                    repair_tables=True
                )

            else:
                raise ValueError(
                    f"Invalid extraction mode: {mode}"
                )

            pages_data.append({
                "page": page_num,
                "text": text
            })

    return pages_data


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=list(EXPERIMENTS.keys()),
        default="raw"
    )

    args = parser.parse_args()

    if not PDF_PATH:
        raise ValueError(
            "PDF_PATH environment variable is not set"
        )

    output_json = EXPERIMENTS[args.mode]["pages_file"]

    if os.path.exists(output_json):
        raise FileExistsError(
            f"{output_json} already exists"
        )

    pages_data = extract_pdf(PDF_PATH, args.mode)

    with open(output_json, "x", encoding="utf-8") as f:
        json.dump(
            pages_data,
            f,
            indent=4,
            ensure_ascii=False
        )

    print(f"Extraction mode: {args.mode}")
    print(f"Saved {len(pages_data)} pages to {output_json}")


if __name__ == "__main__":
    main()