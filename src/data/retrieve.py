"""
retrieve.py — fetch export data from UN Comtrade and merge into per-year mega CSVs.

Two-phase workflow:
    1. fetch_all_exports()  →  data/raw/{year}/{reporter_code}.csv
    2. merge_all()          →  data/mega/{year}_mega.csv

The mega CSV has one row per HS commodity code and one column per reporter country.
"""

import csv
import time
import warnings
from pathlib import Path

import pandas as pd
import requests
import urllib3

from config import COUNTRY_CODE_CSV, MEGA_DIR, RAW_DIR, YEAR_LIST

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# Comtrade legacy API — rate limit is roughly 1 req/s for unauthenticated calls.
_COMTRADE_BASE = "https://comtrade.un.org/api/get"
API_DELAY = 1.0  # seconds between requests


# ---------------------------------------------------------------------------
# Country codes
# ---------------------------------------------------------------------------

def get_reporter_codes(country_code_csv=COUNTRY_CODE_CSV):
    return pd.read_csv(country_code_csv, encoding="ISO-8859-1")["Country Code"].values


# ---------------------------------------------------------------------------
# Single-country fetch
# ---------------------------------------------------------------------------

def fetch_exports(reporter_code, year, raw_dir=RAW_DIR):
    """Fetch one country/year from Comtrade and save to raw_dir/year/reporter_code.csv.

    Raises ValueError if the response contains fewer than 20 6-digit HS codes
    (Comtrade's way of signalling "no data available").
    """
    url = (
        f"{_COMTRADE_BASE}?max=50000&type=C&freq=A&px=HS"
        f"&ps={year}&r={reporter_code}&p=0&rg=2&cc=ALL&fmt=csv"
    )
    year_dir = Path(raw_dir) / str(year)
    year_dir.mkdir(parents=True, exist_ok=True)
    out_path = year_dir / f"{reporter_code}.csv"

    with requests.Session() as s:
        response = s.get(url, verify=False)
        response.raise_for_status()

    rows = list(csv.reader(response.content.decode("utf-8").splitlines()))
    if len(rows) < 2:
        raise ValueError(f"Empty response for reporter={reporter_code}, year={year}")

    header = rows[0]
    try:
        code_col = header.index("Commodity Code")
        value_col = header.index("Trade Value (US$)")
    except ValueError:
        # Fallback: hardcoded positions from the legacy Comtrade CSV format
        code_col, value_col = 21, 31

    df = pd.DataFrame(rows[1:], columns=header)[[header[code_col], header[value_col]]]
    df.columns = ["commodity_code", "dollar_value"]

    # Keep only 6-digit product codes (2-digit codes = chapter totals, etc.)
    df = df[df["commodity_code"].apply(lambda x: len(str(x)) == 6)].copy()
    df["dollar_value"] = pd.to_numeric(df["dollar_value"], errors="coerce").fillna(0)

    if len(df) < 20:
        raise ValueError(f"Too few records for reporter={reporter_code}, year={year}")

    df.to_csv(out_path, index=False)
    return df


# ---------------------------------------------------------------------------
# Bulk fetch with resume support
# ---------------------------------------------------------------------------

def fetch_all_exports(
    reporter_codes=None,
    year_list=YEAR_LIST,
    raw_dir=RAW_DIR,
    delay=API_DELAY,
):
    """Fetch exports for all countries and years, skipping files that already exist.

    Prints '.' for each success and 'X' for each failure (country/year with no data).
    """
    if reporter_codes is None:
        reporter_codes = get_reporter_codes()

    for reporter_code in reporter_codes:
        for year in year_list:
            out_path = Path(raw_dir) / str(year) / f"{reporter_code}.csv"
            if out_path.exists():
                print(".", end="", flush=True)
                continue
            time.sleep(delay)
            try:
                fetch_exports(reporter_code, year, raw_dir)
                print(".", end="", flush=True)
            except KeyboardInterrupt:
                raise
            except Exception:
                print("X", end="", flush=True)
    print()


# ---------------------------------------------------------------------------
# Merge per-year CSVs into mega CSVs
# ---------------------------------------------------------------------------

def merge_year(year, raw_dir=RAW_DIR, mega_dir=MEGA_DIR):
    """Merge all country CSVs for a year into a single wide-format mega CSV.

    Rows = HS commodity codes, columns = reporter country codes.
    """
    year_dir = Path(raw_dir) / str(year)
    files = sorted(year_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files in {year_dir}")

    frames = []
    for f in files:
        df = pd.read_csv(f, dtype={"commodity_code": str})[["commodity_code", "dollar_value"]]
        df["reporter_code"] = f.stem
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)
    combined["dollar_value"] = pd.to_numeric(combined["dollar_value"], errors="coerce").fillna(0)

    mega = combined.pivot_table(
        index="commodity_code",
        columns="reporter_code",
        values="dollar_value",
        aggfunc="sum",
        fill_value=0,
    ).reset_index()
    mega.columns.name = None

    Path(mega_dir).mkdir(parents=True, exist_ok=True)
    out_path = Path(mega_dir) / f"{year}_mega.csv"
    mega.to_csv(out_path, index=False)
    print(f"Merged {year}: {len(mega)} commodity codes, {len(mega.columns) - 1} countries → {out_path}")
    return mega


def merge_all(year_list=YEAR_LIST, raw_dir=RAW_DIR, mega_dir=MEGA_DIR):
    for year in year_list:
        merge_year(year, raw_dir, mega_dir)


# ---------------------------------------------------------------------------
# Service trade data (separate data source — not integrated into mega CSVs)
# ---------------------------------------------------------------------------

def fetch_services(year, mega_dir=MEGA_DIR):
    """Fetch total services exports for all countries from Comtrade (EB02 classification).

    Returns a DataFrame with columns [reporter_code, dollar_value].
    Note: service data uses a different classification than goods (EB02 vs HS)
    and is stored separately from the goods mega CSVs.
    """
    url = (
        f"{_COMTRADE_BASE}?max=50000&type=S&freq=A&px=EB02"
        f"&ps={year}&r=all&p=0&rg=2&cc=200&fmt=csv"
    )
    with requests.Session() as s:
        response = s.get(url, verify=False)
        response.raise_for_status()

    rows = list(csv.reader(response.content.decode("utf-8").splitlines()))
    if len(rows) < 2:
        raise ValueError(f"Empty service response for year={year}")

    header = rows[0]
    df = pd.DataFrame(rows[1:], columns=header)

    try:
        reporter_col = header.index("Reporter Code")
        value_col = header.index("Trade Value (US$)")
    except ValueError:
        reporter_col, value_col = 8, 20  # legacy Comtrade service CSV positions

    df = df[[header[reporter_col], header[value_col]]].copy()
    df.columns = ["reporter_code", "dollar_value"]
    df["dollar_value"] = pd.to_numeric(df["dollar_value"], errors="coerce").fillna(0)

    Path(mega_dir).mkdir(parents=True, exist_ok=True)
    out_path = Path(mega_dir) / f"{year}_services.csv"
    df.to_csv(out_path, index=False)
    print(f"Services {year}: {len(df)} reporters → {out_path}")
    return df
