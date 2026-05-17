"""
retrieve.py — fetch export data from UN Comtrade and merge into per-year mega CSVs.

Uses the new UN Comtrade public API (v1) which requires no authentication key.
Data is fetched at the 2-digit HS chapter level (AG2), which is sufficient for
the 18-category CATEGORY_MAP aggregation in clean.py.

Two-phase workflow:
    1. fetch_all_exports()  ->  data/raw/{year}/{reporter_code}.csv
    2. merge_all()          ->  data/mega/{year}_mega.csv
"""

import json
import time
from pathlib import Path

import pandas as pd
import requests
import urllib3

from config import COUNTRY_CODE_CSV, MEGA_DIR, RAW_DIR, YEAR_LIST

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

_COMTRADE_NEW_BASE = "https://comtradeapi.un.org/public/v1/preview/C/A/HS"
_COMTRADE_REPORTERS_URL = "https://comtrade.un.org/data/cache/reporterAreas.json"

API_DELAY = 1.2  # seconds between requests (stay within public rate limits)


# ---------------------------------------------------------------------------
# Country codes
# ---------------------------------------------------------------------------

def fetch_country_codes(output_path=COUNTRY_CODE_CSV):
    """Fetch reporter country codes from UN Comtrade and save as Country_Code.csv.

    The reporter areas endpoint returns all countries Comtrade tracks, each with
    a numeric id and a plain-text name.  We skip id=0 (World aggregate) and
    any non-numeric ids (e.g. 'all').
    """
    print("Fetching country codes from UN Comtrade...", flush=True)
    with requests.Session() as s:
        r = s.get(_COMTRADE_REPORTERS_URL, verify=False, timeout=30)
        r.raise_for_status()
    results = json.loads(r.content.decode("utf-8-sig"))["results"]
    rows = []
    for d in results:
        try:
            code = int(d["id"])
        except (ValueError, TypeError):
            continue
        if code == 0:
            continue
        rows.append({"Country Code": code, "Country": d["text"]})
    df = pd.DataFrame(rows)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8")
    print(f"Country codes saved: {len(df)} reporters -> {output_path}")
    return df


def get_reporter_codes(country_code_csv=COUNTRY_CODE_CSV):
    if not Path(country_code_csv).exists():
        fetch_country_codes(country_code_csv)
    return pd.read_csv(country_code_csv, encoding="utf-8")["Country Code"].values


# ---------------------------------------------------------------------------
# Single-country fetch (new Comtrade API, no subscription key required)
# ---------------------------------------------------------------------------

def fetch_exports(reporter_code, year, raw_dir=RAW_DIR):
    """Fetch 2-digit HS chapter exports for one country/year from the Comtrade API.

    Uses the new public preview endpoint (no key required).  Data is requested
    at the AG2 (2-digit chapter) aggregation level and summed per chapter to
    remove any duplicate rows caused by sub-partner breakdowns.

    Saves: raw_dir/{year}/{reporter_code}.csv  with columns [commodity_code, dollar_value]

    Raises ValueError when the API returns fewer than 3 chapters — this indicates
    the country has no meaningful export data for that year.
    """
    params = {
        "reporterCode": str(reporter_code),
        "period": str(year),
        "partnerCode": "0",
        "cmdCode": "AG2",
        "flowCode": "X",
    }
    year_dir = Path(raw_dir) / str(year)
    year_dir.mkdir(parents=True, exist_ok=True)
    out_path = year_dir / f"{reporter_code}.csv"

    response = requests.get(_COMTRADE_NEW_BASE, params=params, timeout=30)
    response.raise_for_status()

    payload = response.json()
    records = payload.get("data") or []

    if not records:
        raise ValueError(f"No data for reporter={reporter_code}, year={year}")

    chapter_totals: dict[str, float] = {}
    for rec in records:
        code = str(rec.get("cmdCode", "")).zfill(2)
        value = float(rec.get("fobvalue") or 0.0)
        chapter_totals[code] = chapter_totals.get(code, 0.0) + value

    if len(chapter_totals) < 3:
        raise ValueError(
            f"Too few chapters for reporter={reporter_code}, year={year}: {len(chapter_totals)}"
        )

    df = pd.DataFrame(
        [{"commodity_code": code, "dollar_value": val} for code, val in chapter_totals.items()]
    )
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
    Skips an entire year if the clean CSV already exists in data/clean/.
    """
    from config import CLEAN_DIR
    if reporter_codes is None:
        reporter_codes = get_reporter_codes()

    for year in year_list:
        clean_csv = Path(CLEAN_DIR) / f"{year}_clean.csv"
        if clean_csv.exists():
            print(f"[{year}] clean CSV already exists, skipping fetch.")
            continue
        print(f"[{year}] fetching {len(reporter_codes)} reporters...", flush=True)
        for reporter_code in reporter_codes:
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

    Rows = HS commodity codes (2-digit), columns = reporter country codes.
    Skips silently if the raw directory for this year has no files.
    """
    year_dir = Path(raw_dir) / str(year)
    files = sorted(year_dir.glob("*.csv")) if year_dir.exists() else []
    if not files:
        print(f"Skipping merge for {year}: no raw files in {year_dir}")
        return None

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
    print(f"Merged {year}: {len(mega)} commodity codes, {len(mega.columns) - 1} countries -> {out_path}")
    return mega


def merge_all(year_list=YEAR_LIST, raw_dir=RAW_DIR, mega_dir=MEGA_DIR):
    for year in year_list:
        merge_year(year, raw_dir, mega_dir)


# ---------------------------------------------------------------------------
# Service trade data (not integrated into mega CSVs; legacy endpoint may be down)
# ---------------------------------------------------------------------------

def fetch_services(year, mega_dir=None):
    """Fetch total services exports for all countries from Comtrade.

    Note: the legacy Comtrade services endpoint (EB02) may require authentication.
    Returns None and prints a warning if the endpoint is unavailable.
    """
    print(f"Services fetch for {year}: legacy endpoint deprecated — skipping.")
    return None
