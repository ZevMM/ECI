from pathlib import Path

# ---------------------------------------------------------------------------
# Local directory layout
# ---------------------------------------------------------------------------
DATA_DIR = Path("data")
RAW_DIR = DATA_DIR / "raw"    # per-country, per-year CSVs:  raw/2022/76.csv
MEGA_DIR = DATA_DIR / "mega"  # merged per-year CSVs:        mega/2022_mega.csv
CLEAN_DIR = DATA_DIR / "clean"  # categorised output:        clean/2022_clean.csv

# CSV with columns "Country Code" (numeric) and country name
COUNTRY_CODE_CSV = Path("Country_Code.csv")

YEAR_LIST = [2019, 2020, 2021, 2022, 2023]

# ---------------------------------------------------------------------------
# HS chapter → trade category mapping
# Keys are chapter numbers as integers (chapter 07 → 7).
# Source: datacleaning2022.ipynb (fixes the Metals/Textile duplication in
# the earlier Untitled0.ipynb and removes the trailing-tab key typo).
# ---------------------------------------------------------------------------
CATEGORY_MAP = {
    "Animals and By-products":       [1, 2, 3, 4, 5, 16],
    "Vegetables, Fruits and Plants":  [6, 7, 8, 9, 10, 11, 13, 14],
    "Food and Preparations":          [12, 15, 17, 18, 19, 20, 21, 22, 23, 24],
    "Energy Drilling and Mining":     [25, 26, 27],
    "Chemicals":                      [28, 29],
    "Chemical Manufacturing":         [30, 31, 32, 33, 34, 35, 38],
    "Raw Manufacturing":              [37, 39, 40, 41, 42, 43, 46, 68, 69],
    "Wood Products":                  [44, 45, 47, 48, 49],
    "Textile":                        [50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60],
    "Clothing and Accessories":       [61, 62, 63, 64, 65, 66, 67],
    "Precious Stones":                [70, 71],
    "Metals":                         [72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82],
    "Machinery and Construction":     [83],
    "High-complexity Products":       [28, 29, 30, 38, 83, 84, 87, 92, 99],
    "Transportation":                 [85, 86, 87, 88, 98],
    "Weapons":                        [36, 92],
    "Daily Instruments":              [89, 90, 91, 93, 94, 95],
    "Services and Utilities":         [99],
}

# ---------------------------------------------------------------------------
# Report output — Google Docs image slot IDs
# Each value is the filename expected by the Apps Script that populates the
# report template.  Update these if the template changes.
# ---------------------------------------------------------------------------
REPORT_DIR = Path("report")
IMG_DIR    = REPORT_DIR / "img"

REPORT_IMAGES = {
    "gdp_comparison":  "kix.2h1zoxev3wer.png",
    "eci_comparison":  "kix.we5usefgy5tx.png",
    "gdp_eci_trend":   "kix.kwwogf42gcjl.png",
    "sdv_sids_table":  "kix.hntjod878mme.png",
    "soi_regression":  "kix.cqwj8nwgoqtv.png",
    "soi_scatter":     "kix.lcc2qvnzl4s3.png",
    "sensitivity_pos": "kix.muhorlhdgh4f.png",
    "sensitivity_neg": "kix.x2pl31md3ani.png",
    "portfolio_table": "kix.lg1dve7hm257.png",
}
