"""CLI utility to synchronize between data/csv_editable/stress_responses.csv and data/raw/stress_dataset.xlsx."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.data_loader import DatasetError  # noqa: E402
from backend.dataset_editor import sync_csv_to_xlsx, sync_xlsx_to_csv  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Sync between data/csv_editable/stress_responses.csv (Excel-friendly) and data/raw/stress_dataset.xlsx."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--to-xlsx",
        action="store_true",
        help="Validate data/csv_editable/stress_responses.csv and sync it to data/raw/stress_dataset.xlsx.",
    )
    group.add_argument(
        "--to-csv",
        action="store_true",
        help="Export data/raw/stress_dataset.xlsx to data/csv_editable/stress_responses.csv (utf-8-sig).",
    )
    args = parser.parse_args()

    try:
        if args.to_xlsx:
            result = sync_csv_to_xlsx()
            print(
                f"Synced CSV -> XLSX ({result['total_rows']} rows). "
                f"PII stripped: {result['pii_columns_removed']}. Output: {result['excel_path']}"
            )
        else:
            result = sync_xlsx_to_csv()
            print(
                f"Synced XLSX -> CSV ({result['total_rows']} rows). Output: {result['csv_path']}"
            )
        return 0
    except DatasetError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
