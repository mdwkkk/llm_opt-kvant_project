"""Combine every worksheet in data/*.xlsx into one provenance-tagged CSV."""

import argparse
import csv
import re
import sys
from pathlib import Path

try:
    from openpyxl import load_workbook
except ImportError as exc:
    raise SystemExit("Install openpyxl first: python -m pip install openpyxl") from exc


PROVENANCE_COLUMNS = ("source_file", "source_sheet")


def is_blank(value):
    return value is None or (isinstance(value, str) and not value.strip())


def workbook_sort_key(path):
    if path.name == "1-54_tasks.xlsx":
        return (0, 0, path.name.casefold())
    match = re.fullmatch(r"evaluation_results_(\d+)", path.stem)
    if match:
        return (1, int(match.group(1)), path.name.casefold())
    return (2, 0, path.name.casefold())


def get_headers(worksheet):
    first_row = next(
        worksheet.iter_rows(min_row=1, max_row=1, values_only=True), None
    )
    if first_row is None or all(is_blank(value) for value in first_row):
        return []

    headers = []
    for value in first_row:
        if is_blank(value):
            headers.append(None)
        else:
            headers.append(str(value).strip() if isinstance(value, str) else str(value))

    named_headers = [header for header in headers if header is not None]
    if len(named_headers) != len(set(named_headers)):
        raise ValueError(f"Duplicate column headers in worksheet {worksheet.title!r}")
    conflicts = set(named_headers).intersection(PROVENANCE_COLUMNS)
    if conflicts:
        raise ValueError(
            f"Worksheet {worksheet.title!r} uses reserved columns: "
            f"{', '.join(sorted(conflicts))}"
        )
    return headers


def collect_headers(workbooks):
    columns = list(PROVENANCE_COLUMNS)
    for path in workbooks:
        workbook = load_workbook(path, read_only=True, data_only=True)
        try:
            for worksheet in workbook.worksheets:
                headers = get_headers(worksheet)
                if not headers:
                    continue
                for row_number, row in enumerate(
                    worksheet.iter_rows(min_row=2, values_only=True), start=2
                ):
                    for index, header in enumerate(headers):
                        if header is None and index < len(row) and not is_blank(row[index]):
                            raise ValueError(
                                f"Unnamed column {index + 1} contains data in "
                                f"{path.name}, worksheet {worksheet.title!r}, "
                                f"row {row_number}"
                            )
                for header in headers:
                    if header is not None and header not in columns:
                        columns.append(header)
        finally:
            workbook.close()
    return columns


def combine_workbooks(input_dir, output_path):
    workbooks = sorted(
        (path for path in input_dir.glob("*.xlsx") if not path.name.startswith("~$")),
        key=workbook_sort_key,
    )
    if not workbooks:
        raise ValueError(f"No .xlsx workbooks found in {input_dir}")

    columns = collect_headers(workbooks)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    row_count = 0

    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()

        for path in workbooks:
            workbook = load_workbook(path, read_only=True, data_only=True)
            try:
                for worksheet in workbook.worksheets:
                    headers = get_headers(worksheet)
                    if not headers:
                        continue
                    for row in worksheet.iter_rows(min_row=2, values_only=True):
                        if all(is_blank(value) for value in row):
                            continue
                        record = {
                            "source_file": path.name,
                            "source_sheet": worksheet.title,
                        }
                        for index, header in enumerate(headers):
                            if header is not None and index < len(row):
                                record[header] = row[index]
                        writer.writerow(record)
                        row_count += 1
            finally:
                workbook.close()

    return len(workbooks), row_count


def main():
    default_data_dir = Path(__file__).resolve().parent / "data"
    parser = argparse.ArgumentParser(
        description="Combine workbook worksheets into one CSV with source columns."
    )
    parser.add_argument(
        "--input-dir", type=Path, default=default_data_dir,
        help=f"Directory containing .xlsx files (default: {default_data_dir})",
    )
    parser.add_argument(
        "--output", type=Path, default=default_data_dir / "combined_workbooks.csv",
        help="Output CSV path (default: data/combined_workbooks.csv)",
    )
    args = parser.parse_args()

    try:
        workbook_count, row_count = combine_workbooks(
            args.input_dir, args.output
        )
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Combined {workbook_count} workbooks into {args.output} ({row_count} rows).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())