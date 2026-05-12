"""
clean.py — aggregate mega CSVs from product-level to category-level.

Input:   data/mega/{year}_mega.csv   (rows = HS codes, columns = country codes)
Output:  data/clean/{year}_clean.csv  (rows = countries, columns = trade categories)

Category membership is determined by the two-digit HS chapter prefix of each
commodity code (see CATEGORY_MAP in config.py).
"""

from pathlib import Path

import pandas as pd

from config import CATEGORY_MAP, CLEAN_DIR, COUNTRY_CODE_CSV, MEGA_DIR, YEAR_LIST


# ---------------------------------------------------------------------------
# Country name lookup
# ---------------------------------------------------------------------------

def load_country_names(country_code_csv=COUNTRY_CODE_CSV):
    """Return {str(country_code): country_name} from the Country_Code CSV.

    Handles country codes stored as floats (e.g. "4.0") or ints ("4").
    """
    df = pd.read_csv(country_code_csv, encoding="latin-1")
    code_col, name_col = df.columns[0], df.columns[1]
    result = {}
    for _, row in df.iterrows():
        if pd.isna(row[code_col]):
            continue
        code = str(int(float(row[code_col])))
        result[code] = row[name_col]
    return result


# ---------------------------------------------------------------------------
# HS chapter extraction
# ---------------------------------------------------------------------------

def _hs_chapter(code_str):
    """Return the two-digit HS chapter as an int for a commodity code string.

    Handles codes stored as float strings (e.g. "70200.0" → chapter 7) or
    proper zero-padded strings (e.g. "070200" → chapter 7).
    """
    # Strip the decimal part that pandas introduces when reading floats,
    # then zero-pad to 6 digits so the chapter prefix is always chars [0:2].
    clean = str(code_str).split(".")[0].strip().zfill(6)
    return int(clean[:2])


# ---------------------------------------------------------------------------
# Single-year cleaning
# ---------------------------------------------------------------------------

def clean_mega(mega_csv, country_code_csv=COUNTRY_CODE_CSV, output_path=None):
    """Aggregate one mega CSV from commodity-code level to category level.

    Parameters
    ----------
    mega_csv : path-like
        Wide-format CSV: commodity_code column + one column per reporter country.
    country_code_csv : path-like
        Two-column CSV mapping numeric country codes to country names.
    output_path : path-like, optional
        Defaults to data/clean/{year}_clean.csv derived from mega_csv's stem.
    """
    mega_csv = Path(mega_csv)
    if output_path is None:
        year = mega_csv.stem.replace("_mega", "")
        output_path = Path(CLEAN_DIR) / f"{year}_clean.csv"
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    country_names = load_country_names(country_code_csv)

    raw = pd.read_csv(mega_csv, dtype={"commodity_code": str})
    country_cols = [c for c in raw.columns if c != "commodity_code"]

    # Pre-compute the HS chapter for every row once — reused for all countries.
    chapters = raw["commodity_code"].apply(_hs_chapter)

    categories = list(CATEGORY_MAP.keys())
    chapter_sets = {cat: set(chaps) for cat, chaps in CATEGORY_MAP.items()}

    rows = []
    for col in country_cols:
        # Normalise "4.0" → "4" before looking up the country name.
        code_key = str(int(float(col)))
        country_name = country_names.get(code_key, code_key)

        values = pd.to_numeric(raw[col], errors="coerce").fillna(0)

        row = {"Country": country_name}
        for cat in categories:
            mask = chapters.isin(chapter_sets[cat])
            row[cat] = float(values[mask].sum())
        rows.append(row)

    result = pd.DataFrame(rows, columns=["Country"] + categories)
    result.to_csv(output_path, index=False)
    print(f"Cleaned {mega_csv.name}: {len(result)} countries → {output_path}")
    return result


# ---------------------------------------------------------------------------
# Batch cleaning
# ---------------------------------------------------------------------------

def clean_all(year_list=YEAR_LIST, mega_dir=MEGA_DIR, country_code_csv=COUNTRY_CODE_CSV):
    """Clean mega CSVs for all years in year_list."""
    mega_dir = Path(mega_dir)
    for year in year_list:
        mega_csv = mega_dir / f"{year}_mega.csv"
        if mega_csv.exists():
            clean_mega(mega_csv, country_code_csv)
        else:
            print(f"Skipping {year}: {mega_csv} not found")
