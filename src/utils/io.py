"""
utils/io.py — shared file I/O and DataFrame helpers used across the pipeline.
"""

import csv
from pathlib import Path

import numpy as np
import pandas as pd
import requests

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
        if np.sum(values.astype(float)) > 0:
            matrix.append(list(row))
    return matrix


def load_clean_csvs(
    clean_dir: str | Path,
    years: list[int],
) -> dict[int, list[list]]:
    """Read clean CSVs for each year and return a dict of {year: matrix}.

    Years with no clean CSV are skipped with a warning rather than raising.
    """
    clean_dir = Path(clean_dir)
    matrices = {}
    for year in years:
        path = clean_dir / f"{year}_clean.csv"
        if not path.exists():
            print(f"Warning: clean CSV not found for {year}, skipping ({path})")
            continue
        df = pd.read_csv(path)
        matrices[year] = df_to_matrix(df)
    if not matrices:
        raise FileNotFoundError(f"No clean CSVs found in {clean_dir} for years {years}")
    return matrices


# ---------------------------------------------------------------------------
# GDP helpers
# ---------------------------------------------------------------------------

_WB_GDP_URL = "https://api.worldbank.org/v2/country/all/indicator/NY.GDP.MKTP.CD"


def fetch_gdp(output_path: str | Path, years: list[int] | None = None) -> pd.DataFrame:
    """Fetch GDP (current USD) from the World Bank API and save to CSV.

    The saved CSV has columns: "Country Name", then one column per year
    (e.g. "2019", "2020", ...).  This matches the format expected by load_gdp().
    """
    if years is None:
        years = list(range(2019, 2025))

    date_range = f"{min(years)}:{max(years)}"
    params = {"format": "json", "per_page": 500, "date": date_range, "page": 1}

    print(f"Fetching GDP data from World Bank ({date_range})...", flush=True)
    records: list = []
    while True:
        r = requests.get(_WB_GDP_URL, params=params, timeout=60)
        r.raise_for_status()
        meta, page_data = r.json()
        records.extend(page_data)
        if params["page"] >= meta["pages"]:
            break
        params["page"] += 1

    year_strs = [str(y) for y in years]
    country_data: dict[str, dict] = {}
    for rec in records:
        if rec.get("value") is None:
            continue
        country_name = rec["country"]["value"]
        year = rec["date"]
        if year in year_strs:
            country_data.setdefault(country_name, {})[year] = rec["value"]

    rows = []
    for country_name, year_vals in country_data.items():
        row = {"Country Name": country_name}
        for y in year_strs:
            row[y] = year_vals.get(y)
        rows.append(row)

    df = pd.DataFrame(rows, columns=["Country Name"] + year_strs)
    df = df.dropna(subset=year_strs, how="all")

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"GDP data saved: {len(df)} countries -> {output_path}")
    return df


def load_gdp(path: str | Path) -> tuple[pd.DataFrame, dict]:
    """Load the GDP CSV, normalise country names, and build a year-value dict.

    If the file does not exist it is fetched from the World Bank API first.

    Returns:
        gdp_df        : normalised DataFrame
        gdp_range_dict: {country_name: [(year_str, value), ...]} for available years
    """
    if not Path(path).exists():
        fetch_gdp(path)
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
