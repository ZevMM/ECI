"""
pipeline.py — run the full data pipeline end-to-end.

Usage:
    python pipeline.py                  # fetch + merge + clean all years
    python pipeline.py --merge-only     # skip fetching (use existing raw CSVs)
    python pipeline.py --clean-only     # skip fetching and merging
"""

import argparse

from config import YEAR_LIST
from data.retrieve import fetch_all_exports, merge_all
from data.clean import clean_all


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--merge-only", action="store_true")
    parser.add_argument("--clean-only", action="store_true")
    args = parser.parse_args()

    if not args.merge_only and not args.clean_only:
        print("=== Fetching raw export data ===")
        fetch_all_exports(year_list=YEAR_LIST)

    if not args.clean_only:
        print("=== Merging into mega CSVs ===")
        merge_all(year_list=YEAR_LIST)

    print("=== Cleaning into category CSVs ===")
    clean_all(year_list=YEAR_LIST)


if __name__ == "__main__":
    main()
