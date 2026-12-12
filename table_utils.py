def merge_continuation_rows(rows: list[list[str | None]]) -> list[list[str | None]]:
    corrected=[]
    for row in rows:
        empty_row=all(cell in ("", None) for cell in row)
        if empty_row:
            continue
        conti=all(cell in ("", None) for cell in row[1:])
        if conti and len(corrected) > 1:
            corrected[-1][0]+=" "+row[0]
        else:
            corrected.append(row.copy())
    return corrected

def serialize_table(rows: list[list[str | None]]) -> str:
    if not rows:
        return ""

    headers = rows[0]
    serialized_rows = []

    for row in rows[1:]:
        fields = []

        for header, value in zip(headers, row):
            if value is None:
                value = ""

            fields.append(f"{header}: {value}")

        serialized_rows.append("\n".join(fields))

    return "\n\n".join(serialized_rows)

    

