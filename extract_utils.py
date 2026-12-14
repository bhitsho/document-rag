import pymupdf
import re
import os
from dotenv import load_dotenv

load_dotenv()

PDF_PATH = os.getenv("PDF_PATH")
if not PDF_PATH:
    raise ValueError("PDF_PATH environment variable is not set")
filename = PDF_PATH

def is_table_block(block_bbox: tuple,table_bboxes: list[tuple]) -> bool:

    block_rect = pymupdf.Rect(block_bbox)

    for box in table_bboxes:
        table_rect = pymupdf.Rect(box)

        if block_rect.intersects(table_rect):
            return True

    return False


def is_equation_block(text: str) -> bool:
    pattern = r"\(\d+\.\d+\)\s*$"
    return bool(re.search(pattern, text))


def is_heading_block(block: dict) -> bool:
    sizes = []

    for line in block["lines"]:
        for span in line["spans"]:
            if span["text"].strip():
                sizes.append(span["size"])

    return bool(sizes) and all(size >= 14 for size in sizes)

def get_table_index(block_bbox: tuple,table_bboxes: list[tuple]) -> int | None:

    block_rect = pymupdf.Rect(block_bbox)
    
    for i, box in enumerate(table_bboxes):
        table_rect = pymupdf.Rect(box)
    
        if block_rect.intersects(table_rect):
            return i
    
    return None



