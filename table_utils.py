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

    
def repair_merged_headers(
    rows: list[list[str | None]]
) -> list[list[str | None]]:

    if not rows:
        return []

    corrected = [row.copy() for row in rows]

    header = corrected[0]

    for i in range(len(header) - 1):

        if header[i] == "SMAPE % ∆MAE" and header[i + 1] is None:

            header[i] = "SMAPE %"
            header[i + 1] = "∆MAE"

    return corrected

def repair_grouped_headers(
    rows: list[list[str | None]]
) -> list[list[str | None]]:

    if len(rows) < 2:
        return rows

    expected_header = [
        "Model", "", "Satellite Only", None,
        "", "", "Ensemble Fusion", None
    ]

    expected_subheader = [
        "", "R2", "SMAPE", "MAE", "RMSE",
        "R2", "SMAPE", "MAE RMSE"
    ]

    # Only repair the recognized table structure
    if rows[0] != expected_header:
        return rows

    if rows[1] != expected_subheader:
        return rows

    corrected = [
        ["Model", "Configuration", "R2",
         "SMAPE", "MAE", "RMSE"]
    ]

    for row in rows[2:]:

        if len(row) != 8:
            raise ValueError(
                f"Unexpected comparison row: {row}"
            )

        if row[7] is None:
            raise ValueError("Missing MAE and RMSE values")

        merged_values = row[7].split()

        if len(merged_values) != 2:
            raise ValueError(
                f"Cannot separate MAE and RMSE: {row[7]}"
            )

        mae, rmse = merged_values

        satellite_row = [
            row[0],
            "Satellite Only",
            row[1],
            row[2],
            row[3],
            row[4]
        ]

        ensemble_row = [
            row[0],
            "Ensemble Fusion",
            row[5],
            row[6],
            mae,
            rmse
        ]

        corrected.append(satellite_row)
        corrected.append(ensemble_row)

    return corrected

def repair_table(
    rows: list[list[str | None]]
) -> list[list[str | None]]:

    rows = repair_merged_headers(rows)
    rows = repair_grouped_headers(rows)

    return rows
