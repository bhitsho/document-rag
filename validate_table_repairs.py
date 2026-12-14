import pymupdf
import sys

from extract import PDF_PATH, START_PAGE
from table_utils import repair_table, merge_continuation_rows

sys.stdout.reconfigure(encoding="utf-8")

total_tables = 0
repaired_tables = 0
unchanged_tables = 0

with pymupdf.open(PDF_PATH) as doc:

    for page_num, page in enumerate(
        doc[START_PAGE - 1:], start=1
    ):

        tables = page.find_tables()

        for i, table in enumerate(tables.tables):

            total_tables += 1

            original = table.extract()
            repaired = repair_table(original)

            assert repair_table(repaired) == repaired

            if original != repaired:

                repaired_tables += 1

                print(f"\nPage: {page_num}")
                print(f"Table: {i + 1}")

                print("\nOriginal header:")
                print(original[0])

                print("\nRepaired header:")
                print(repaired[0])

                print("\nRepaired rows:")

                for row in repaired[1:]:
                    print(row)

            else:
                unchanged_tables += 1

            merged = merge_continuation_rows(repaired)

            if merged:
                width = len(merged[0])

                assert all(
                    len(row) == width for row in merged
                ), f"Inconsistent columns on page {page_num}"

print("\n----- Validation Summary -----")
print(f"Total tables: {total_tables}")
print(f"Repaired tables: {repaired_tables}")
print(f"Unchanged tables: {unchanged_tables}")

assert total_tables == 12
assert repaired_tables == 2
assert unchanged_tables == 10

print("All validation checks passed.")