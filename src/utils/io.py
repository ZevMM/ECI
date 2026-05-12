"""
utils/io.py — shared file I/O and DataFrame helpers used across the pipeline.
"""

import csv
from pathlib import Path

import numpy as np
import pandas as pd

from utils.names import normalise_country_names


# ---------------------------------------------------------------------------
# Matrix helpers
# ---------------------------------------------------------------------------

def df_to_matrix(df: pd.DataFrame) -> list[list]:
    """Convert a clean CSV (rows = countries, cols = categories) to the list-of-lists
    matrix format expected by the metrics functions.

    Rows with all-zero export values are dropped — they would create divide-by-zero
    errors in compute_mcp.

    Returns:
        matrix[0]    = header row: ['Country', cat1, cat2, ...]
        matrix[1:]   = one row per country: [country_name, v1, v2, ...]
    """
    df = normalise_country_names(df.copy())
    matrix = [list(df.columns)]
    for row in df.to_numpy():
        values = np.array(row[1:], dtype=str)
        # Strip underscore-encoded missing markers used in some legacy exports
        values = np.char.strip(values, chars="_")
        if np.min(values.astype(float)) > 0:
            matrix.append(list(row))
    return matrix


def load_clean_csvs(
    clean_dir: str | Path,
    years: list[int],
) -> dict[int, list[list]]:
    """Read clean CSVs for each year and return a dict of {year: matrix}."""
    clean_dir = Path(clean_dir)
    matrices = {}
    for year in years:
        path = clean_dir / f"{year}clean.csv"
        if not path.exists():
            raise FileNotFoundError(f"Clean CSV not found: {path}")
        df = pd.read_csv(path)
        matrices[year] = df_to_matrix(df)
    return matrices


# ---------------------------------------------------------------------------
# GDP helpers
# ---------------------------------------------------------------------------

def load_gdp(path: str | Path) -> tuple[pd.DataFrame, dict]:
    """Load the GDP CSV, normalise country names, and build a year-value dict.

    Returns:
        gdp_df        : normalised DataFrame
        gdp_range_dict: {country_name: [(year_str, value), ...]} for available years
    """
    gdp_df = pd.read_csv(path)
    gdp_df = gdp_df.drop(columns=["Country Code", "Series Name"], errors="ignore")
    if "Country Name" in gdp_df.columns:
        gdp_df = gdp_df.rename(columns={"Country Name": "Country"})

    gdp_df = normalise_country_names(gdp_df)

    gdp_range_dict: dict[str, list] = {}
    year_cols = [c for c in gdp_df.columns if c != "Country"]
    for _, row in gdp_df.iterrows():
        country = row["Country"]
        year_values = [
            (col, row[col])
            for col in year_cols
            if pd.notna(row[col]) and pd.notna(pd.to_numeric(row[col], errors="coerce"))
        ]
        gdp_range_dict[country] = year_values

    return gdp_df, gdp_range_dict


def find_missing_gdp(gdp_df: pd.DataFrame, n_recent_years: int = 4) -> pd.DataFrame:
    """Return a DataFrame listing (Country, Year) pairs with missing GDP values."""
    year_cols = gdp_df.columns[-n_recent_years:]
    missing = []
    for _, row in gdp_df.iterrows():
        for col in year_cols:
            if pd.isna(row[col]) or pd.isna(pd.to_numeric(row[col], errors="coerce")):
                missing.append((row["Country"], col))
    return pd.DataFrame(missing, columns=["Country", "Year"])


# ---------------------------------------------------------------------------
# Legacy CSV reader (used by SDV/SIDS and Sensitivity)
# ---------------------------------------------------------------------------

def read_csv_matrix(filepath: str | Path, encoding: str = "utf-8") -> list[list]:
    """Read a CSV into a list-of-lists, converting numeric strings to float.

    This replicates the original `read_country` / `read_it` pattern used in the
    SDV/SIDS and Sensitivity sections.
    """
    matrix = []
    with open(filepath, encoding=encoding, newline="") as f:
        for row in csv.reader(f):
            parsed = []
            for cell in row:
                try:
                    parsed.append(float(cell))
                except ValueError:
                    parsed.append(cell)
            matrix.append(parsed)
    return matrix


# ---------------------------------------------------------------------------
# Misc helpers
# ---------------------------------------------------------------------------

def rank(score_dict: dict) -> list:
    """Return keys sorted by descending score value.

    Used in SDV/SIDS to produce ranked product/country lists.
    """
    return sorted(score_dict, key=score_dict.get, reverse=True)
