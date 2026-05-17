"""
run_batch.py — Run ECI_Pipeline.ipynb for multiple countries sequentially.

Usage:
    python run_batch.py

For each country the script patches the config cell, executes the notebook
via nbconvert (fresh kernel), and saves outputs to report/{Country}/.

Skipped (no data): Russia, Chad
Algeria uses MAIN_YEAR=2024 (only year available).
"""

import json
import subprocess
import sys
import textwrap
from pathlib import Path


COUNTRY_CONFIGS = {
    "Canada": {
        "CATEGORY": "developed",
        "COMPARABLE_COUNTRIES": ["Canada", "USA", "Australia", "United Kingdom", "Germany"],
        "SDV_LEADING":  ["Germany", "Japan", "South Korea", "Switzerland", "Sweden"],
        "SDV_EMERGING": ["Mexico", "Brazil", "Poland", "Turkey"],
        "SDV_PEERS":    ["Canada", "USA", "United Kingdom", "Australia", "France"],
        "MAIN_YEAR": 2023,
        "COMP_YEAR": 2022,
    },
    "Saudi Arabia": {
        "CATEGORY": "emerging",
        "COMPARABLE_COUNTRIES": ["Saudi Arabia", "United Arab Emirates", "Kuwait", "Qatar", "Bahrain"],
        "SDV_LEADING":  ["Germany", "Japan", "South Korea", "USA", "France"],
        "SDV_EMERGING": ["United Arab Emirates", "Malaysia", "Turkey", "Indonesia"],
        "SDV_PEERS":    ["Saudi Arabia", "United Arab Emirates", "Kuwait", "Qatar", "Oman"],
        "MAIN_YEAR": 2023,
        "COMP_YEAR": 2022,
    },
    "Singapore": {
        "CATEGORY": "developed",
        "COMPARABLE_COUNTRIES": ["Singapore", "South Korea", "Japan", "Germany", "Netherlands"],
        "SDV_LEADING":  ["Germany", "Japan", "South Korea", "Switzerland", "USA"],
        "SDV_EMERGING": ["Malaysia", "Thailand", "Indonesia", "Vietnam"],
        "SDV_PEERS":    ["Singapore", "South Korea", "Japan", "Netherlands", "Israel"],
        "MAIN_YEAR": 2023,
        "COMP_YEAR": 2022,
    },
    "Sweden": {
        "CATEGORY": "developed",
        "COMPARABLE_COUNTRIES": ["Sweden", "Germany", "Denmark", "Norway", "Finland"],
        "SDV_LEADING":  ["Germany", "Japan", "South Korea", "Switzerland", "USA"],
        "SDV_EMERGING": ["Poland", "Czechia", "Turkey", "Romania"],
        "SDV_PEERS":    ["Sweden", "Germany", "Denmark", "Norway", "Finland"],
        "MAIN_YEAR": 2023,
        "COMP_YEAR": 2022,
    },
    "Thailand": {
        "CATEGORY": "emerging",
        "COMPARABLE_COUNTRIES": ["Thailand", "Malaysia", "Vietnam", "Philippines", "Indonesia"],
        "SDV_LEADING":  ["Germany", "Japan", "South Korea", "Singapore", "USA"],
        "SDV_EMERGING": ["China", "Malaysia", "Vietnam", "Indonesia"],
        "SDV_PEERS":    ["Thailand", "Malaysia", "Vietnam", "Philippines", "Indonesia"],
        "MAIN_YEAR": 2023,
        "COMP_YEAR": 2022,
    },
    "United Arab Emirates": {
        "CATEGORY": "emerging",
        "COMPARABLE_COUNTRIES": ["United Arab Emirates", "Saudi Arabia", "Kuwait", "Qatar", "Bahrain"],
        "SDV_LEADING":  ["Germany", "Japan", "South Korea", "Singapore", "France"],
        "SDV_EMERGING": ["Saudi Arabia", "Turkey", "Malaysia", "Indonesia"],
        "SDV_PEERS":    ["United Arab Emirates", "Saudi Arabia", "Kuwait", "Qatar", "Oman"],
        "MAIN_YEAR": 2023,
        "COMP_YEAR": 2022,
    },
    "United Kingdom": {
        "CATEGORY": "developed",
        "COMPARABLE_COUNTRIES": ["United Kingdom", "Germany", "France", "Italy", "Netherlands"],
        "SDV_LEADING":  ["Germany", "Japan", "South Korea", "Switzerland", "USA"],
        "SDV_EMERGING": ["Poland", "Czechia", "Turkey", "Romania"],
        "SDV_PEERS":    ["United Kingdom", "Germany", "France", "Italy", "Netherlands"],
        "MAIN_YEAR": 2023,
        "COMP_YEAR": 2022,
    },
    "Vietnam": {
        "CATEGORY": "emerging",
        "COMPARABLE_COUNTRIES": ["Vietnam", "Singapore", "Malaysia", "Philippines"],
        "SDV_LEADING":  ["France", "Greece", "Portugal"],
        "SDV_EMERGING": ["China", "Singapore", "Thailand"],
        "SDV_PEERS":    ["Vietnam", "Greece", "Poland", "Portugal", "France"],
        "MAIN_YEAR": 2023,
        "COMP_YEAR": 2022,
    },
    "Germany": {
        "CATEGORY": "developed",
        "COMPARABLE_COUNTRIES": ["Germany", "France", "United Kingdom", "Italy", "Netherlands"],
        "SDV_LEADING":  ["Japan", "South Korea", "Switzerland", "USA", "Sweden"],
        "SDV_EMERGING": ["Poland", "Czechia", "Turkey", "Romania"],
        "SDV_PEERS":    ["Germany", "France", "United Kingdom", "Italy", "Netherlands"],
        "MAIN_YEAR": 2023,
        "COMP_YEAR": 2022,
    },
    "Ireland": {
        "CATEGORY": "developed",
        "COMPARABLE_COUNTRIES": ["Ireland", "United Kingdom", "Netherlands", "Denmark", "Belgium"],
        "SDV_LEADING":  ["Germany", "Japan", "South Korea", "Switzerland", "USA"],
        "SDV_EMERGING": ["Poland", "Czechia", "Hungary", "Romania"],
        "SDV_PEERS":    ["Ireland", "United Kingdom", "Netherlands", "Denmark", "Belgium"],
        "MAIN_YEAR": 2023,
        "COMP_YEAR": 2022,
    },
    "Panama": {
        "CATEGORY": "emerging",
        "COMPARABLE_COUNTRIES": ["Panama", "Colombia", "Costa Rica", "Peru", "Ecuador"],
        "SDV_LEADING":  ["Germany", "Japan", "South Korea", "USA", "Canada"],
        "SDV_EMERGING": ["Colombia", "Mexico", "Peru", "Brazil"],
        "SDV_PEERS":    ["Panama", "Colombia", "Costa Rica", "Peru", "Ecuador"],
        "MAIN_YEAR": 2023,
        "COMP_YEAR": 2022,
    },
    "Algeria": {
        "CATEGORY": "emerging",
        "COMPARABLE_COUNTRIES": ["Algeria", "Morocco", "Tunisia", "Egypt", "Nigeria"],
        "SDV_LEADING":  ["Germany", "France", "Italy", "Spain", "South Korea"],
        "SDV_EMERGING": ["Morocco", "Tunisia", "Egypt", "Turkey"],
        "SDV_PEERS":    ["Algeria", "Morocco", "Tunisia", "Egypt", "Nigeria"],
        "MAIN_YEAR": 2024,
        "COMP_YEAR": 2023,
    },
    "Indonesia": {
        "CATEGORY": "emerging",
        "COMPARABLE_COUNTRIES": ["Indonesia", "Malaysia", "Thailand", "Vietnam", "Philippines"],
        "SDV_LEADING":  ["Germany", "Japan", "South Korea", "China", "USA"],
        "SDV_EMERGING": ["Malaysia", "Vietnam", "Thailand", "Philippines"],
        "SDV_PEERS":    ["Indonesia", "Malaysia", "Thailand", "Vietnam", "Philippines"],
        "MAIN_YEAR": 2023,
        "COMP_YEAR": 2022,
    },
    "Poland": {
        "CATEGORY": "developed",
        "COMPARABLE_COUNTRIES": ["Poland", "Germany", "Czechia", "Hungary", "Romania"],
        "SDV_LEADING":  ["Germany", "Japan", "South Korea", "Switzerland", "USA"],
        "SDV_EMERGING": ["Czechia", "Hungary", "Romania", "Turkey"],
        "SDV_PEERS":    ["Poland", "Germany", "Czechia", "Hungary", "Romania"],
        "MAIN_YEAR": 2023,
        "COMP_YEAR": 2022,
    },
    "Ghana": {
        "CATEGORY": "emerging",
        "COMPARABLE_COUNTRIES": ["Ghana", "Nigeria", "Kenya", "Morocco", "Senegal"],
        "SDV_LEADING":  ["Germany", "France", "USA", "South Korea", "Japan"],
        "SDV_EMERGING": ["Nigeria", "Kenya", "Egypt", "Morocco"],
        "SDV_PEERS":    ["Ghana", "Nigeria", "Kenya", "Morocco", "Senegal"],
        "MAIN_YEAR": 2023,
        "COMP_YEAR": 2022,
    },
    "Lebanon": {
        "CATEGORY": "emerging",
        "COMPARABLE_COUNTRIES": ["Lebanon", "Jordan", "Tunisia", "Morocco", "Egypt"],
        "SDV_LEADING":  ["Germany", "France", "Italy", "Spain", "South Korea"],
        "SDV_EMERGING": ["Turkey", "Egypt", "Morocco", "Tunisia"],
        "SDV_PEERS":    ["Lebanon", "Jordan", "Tunisia", "Morocco", "Egypt"],
        "MAIN_YEAR": 2023,
        "COMP_YEAR": 2022,
    },
}


def build_config_source(country: str, cfg: dict) -> str:
    comp = repr(cfg["COMPARABLE_COUNTRIES"])
    leading = repr(cfg["SDV_LEADING"])
    emerging = repr(cfg["SDV_EMERGING"])
    peers = repr(cfg["SDV_PEERS"])
    return textwrap.dedent(f"""\
        # ── Country of interest ──────────────────────────────────────────────────────
        MAIN_COUNTRY = {country!r}

        # ── Peer countries for comparison graphs ─────────────────────────────────────
        COMPARABLE_COUNTRIES = {comp}

        # ── SDV reference groups ──────────────────────────────────────────────────────
        SDV_LEADING   = {leading}
        SDV_EMERGING  = {emerging}
        SDV_PEERS     = {peers}

        # ── Years to analyse ─────────────────────────────────────────────────────────
        YEARS      = [2019, 2020, 2021, 2022, 2023, 2024]
        MAIN_YEAR  = {cfg["MAIN_YEAR"]}
        COMP_YEAR  = {cfg["COMP_YEAR"]}

        # ── Report category ───────────────────────────────────────────────────────────
        CATEGORY = {cfg["CATEGORY"]!r}

        # ── Greedy algorithm mode ────────────────────────────────────────────────────
        GREEDY_EXACT = True

        # ── File paths ────────────────────────────────────────────────────────────────
        COUNTRY_CODE_CSV = Path("Country_Code.csv")
        GDP_CSV          = Path("data/GDP.csv")
        RAW_DIR          = Path("data/raw")
        MEGA_DIR         = Path("data/mega")
        CLEAN_DIR        = Path("data/clean")
        RESULTS_DIR      = Path("results")
        RESULTS_DIR.mkdir(exist_ok=True)

        # ── Report output (country-specific subdirectory) ─────────────────────────────
        REPORT_DIR = Path("report") / MAIN_COUNTRY
        IMG_DIR    = REPORT_DIR / "img"
        IMG_DIR.mkdir(parents=True, exist_ok=True)
        jsonout  = {{"[Country]": MAIN_COUNTRY, "[Start Year]": YEARS[0], "[End Year]": YEARS[-1], "[RID COMP YEAR]": COMP_YEAR}}
        jsonpath = REPORT_DIR / f"{{MAIN_COUNTRY}}.json"

        print(f"Main country : {{MAIN_COUNTRY}}")
        print(f"Years        : {{YEARS}}")
        print(f"Report dir   : {{REPORT_DIR.resolve()}}")
    """)


def patch_and_run(country: str, cfg: dict) -> bool:
    nb_path = Path("ECI_Pipeline.ipynb")

    with open(nb_path, encoding="utf-8") as f:
        nb = json.load(f)

    for cell in nb["cells"]:
        if cell.get("id") == "cell-cfg-code":
            cell["source"] = build_config_source(country, cfg)
            cell["outputs"] = []
            cell["execution_count"] = None
            break

    with open(nb_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)

    print(f"\n{'='*60}")
    print(f"  Running: {country}")
    print(f"{'='*60}")

    result = subprocess.run(
        [sys.executable, "-m", "nbconvert",
         "--to", "notebook", "--execute", "--inplace",
         "--ExecutePreprocessor.timeout=1800",
         str(nb_path)],
        capture_output=False,
    )

    if result.returncode != 0:
        print(f"  [FAILED] {country} — nbconvert exit code {result.returncode}")
        return False

    print(f"  [OK] {country} — saved to report/{country}/")
    return True


if __name__ == "__main__":
    results = {}
    for country, cfg in COUNTRY_CONFIGS.items():
        ok = patch_and_run(country, cfg)
        results[country] = "OK" if ok else "FAILED"

    print("\n\nBatch summary:")
    for country, status in results.items():
        print(f"  {status:6}  {country}")
