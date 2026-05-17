"""
analysis/sdv_sids.py — SDV (Structural Development Vectors) and SIDS analysis.

Source: Spring2026.ipynb cells 72–73.

SDV compares a country's opportunity-gain profile against benchmark groups
(leading economies, emerging peers, SIDS basket) to surface which products
to develop next.  The full ranked list is also written to a text file together
with a sequential "enter one product at a time" strategy (up to 20 iterations).
"""

import copy
import operator
from pathlib import Path

import numpy as np
import pandas as pd

from metrics.complexity import compute_mcp, compute_mpp, compute_pci
from metrics.proximity import compute_proximity, compute_distance
from metrics.opportunity import compute_opportunity_gain, compute_marginal_opportunity_gain
from utils.io import df_to_matrix


# UN Small Island Developing States represented in trade data.
# This is a fixed UN classification, not user configuration.
_SIDS_COUNTRIES = [
    "Bahamas", "Barbados", "Belize", "Cuba", "Dominican Republic",
    "Grenada", "Guyana", "Haiti", "Jamaica", "St. Lucia",
    "Trinidad and Tobago", "Fiji", "Kiribati", "Maldives",
    "Marshall Islands", "Mauritius", "Papua New Guinea", "Samoa",
    "Seychelles", "Solomon Islands", "Timor-Leste", "Tonga",
    "Vanuatu", "Cape Verde", "Comoros", "Sao Tome and Principe",
]


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _pipeline(matrix: list) -> tuple:
    """Run the full metrics pipeline on a list-of-lists matrix.

    Returns:
        country_list, product_list, mcp, product_sum, country_sum, og, marginal
    """
    country_list, product_list, mcp, product_sum, country_sum = compute_mcp(matrix)
    mpp = compute_mpp(mcp)
    pci = compute_pci(mpp)
    proximity = compute_proximity(mcp, product_sum)
    distance = compute_distance(mcp, proximity)
    og = compute_opportunity_gain(mcp, proximity, pci, distance)
    marginal = compute_marginal_opportunity_gain(mcp, og, country_sum, product_sum, matrix)
    return country_list, product_list, mcp, product_sum, country_sum, og, marginal


def _rank_by_group(
    og_dict: dict,
    product_list: list,
    country_list: list,
    mcp: list,
    group: list,
) -> list[tuple]:
    """Return (product, og_score) tuples sorted descending, filtered to products
    exported competitively (MCP=1) by at least one country in *group*.

    Falls back to the full ranked list when no group member appears in the data.
    """
    mcp_arr = np.array(mcp)
    indices = [i for i, c in enumerate(country_list) if c in group]
    if not indices:
        return sorted(og_dict.items(), key=operator.itemgetter(1), reverse=True)
    exported = mcp_arr[indices, :].max(axis=0).astype(bool)   # (n_products,)
    prod_idx = {p: i for i, p in enumerate(product_list)}
    filtered = {p: v for p, v in og_dict.items() if exported[prod_idx[p]]}
    return sorted(filtered.items(), key=operator.itemgetter(1), reverse=True)


def _write_strategy(
    output_dir: str,
    country: str,
    country_index: int,
    product_list: list,
    matrix: list,
) -> None:
    """Simulate a sequential product-entry strategy and write results to a text file.

    At each step the product with the highest marginal opportunity gain is chosen,
    its export value is set to 130 % of the "required" level (world-average share),
    and the full pipeline is re-run.  Repeats up to 20 times or until no positive
    marginal gain remains.
    """
    out_path = Path(output_dir) / f"{country}.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    sim_matrix = copy.deepcopy(matrix)
    (_, _, _, sim_ps, sim_cs, _, sim_marg) = _pipeline(sim_matrix)
    sim_marginal = list(sim_marg[country_index])

    with open(out_path, "w") as f:
        f.write("Before Iteration:\n")
        for p, v in zip(product_list, sim_marginal):
            f.write(f"{p}: {v}\n")
        f.write("\n")

        ite_round = 0
        while max(sim_marginal) > 0 and ite_round < 20:
            ite_round += 1
            industry_index = int(np.argmax(sim_marginal))
            industry = product_list[industry_index]

            total_sum = sum(sim_ps)
            required = sim_ps[industry_index] * sim_cs[country_index] / total_sum
            increase = required - float(sim_matrix[country_index + 1][industry_index + 1])
            f.write(f"increase {industry} in {country} by {increase} USD\n")

            sim_matrix[country_index + 1][industry_index + 1] = required * 1.3

            (_, _, _, sim_ps, sim_cs, _, sim_marg) = _pipeline(sim_matrix)
            sim_marginal = list(sim_marg[country_index])

            f.write(f"Iteration {ite_round}:\n")
            for p, v in zip(product_list, sim_marginal):
                f.write(f"{p}: {v}\n")
            f.write("\n")

        f.write(f"{country} completed\n")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def sdv_and_sids(
    country: str,
    year: int,
    clean_csv_path: str,
    leading_economies: list | None = None,
    peer_economies: list | None = None,
    output_dir: str | None = None,
    img_path: str | None = None,
) -> dict:
    """Run the full SDV and SIDS analysis for one country and year.

    Args:
        country           : canonical country name
        year              : analysis year (informational; CSV is read from clean_csv_path)
        clean_csv_path    : path to the clean CSV for this year
        leading_economies : benchmark group of high-ECI countries
        peer_economies    : benchmark group of peer/emerging countries
        output_dir        : if given, write the sequential strategy text file here
        img_path          : if given, save a styled PNG summary table here

    Returns:
        {
          "sdv":         ranked (product, og_score) list — full opportunity gain
          "sdv_leading": ranked list filtered to products leading economies export
          "sdv_peers":   ranked list filtered to products peer economies export
          "sids":        ranked list filtered to products SIDS basket exports
        }
        Returns {} when country is not found in the dataset.
    """
    if leading_economies is None:
        leading_economies = ["Germany", "Japan", "USA", "South Korea", "Singapore"]
    if peer_economies is None:
        peer_economies = ["Malaysia", "Philippines", "Thailand", "Indonesia"]
    df = pd.read_csv(clean_csv_path)
    matrix = df_to_matrix(df)

    (country_list, product_list, mcp,
     product_sum, country_sum, og, marginal) = _pipeline(matrix)

    country_index = next(
        (i for i, c in enumerate(country_list) if c == country), None
    )
    if country_index is None:
        return {}

    og_dict = dict(zip(product_list, og[country_index]))
    sdv_full = sorted(og_dict.items(), key=operator.itemgetter(1), reverse=True)

    result = {
        "sdv":         sdv_full,
        "sdv_leading": _rank_by_group(og_dict, product_list, country_list, mcp, leading_economies),
        "sdv_peers":   _rank_by_group(og_dict, product_list, country_list, mcp, peer_economies),
        "sids":        _rank_by_group(og_dict, product_list, country_list, mcp, _SIDS_COUNTRIES),
    }

    if output_dir is not None:
        _write_strategy(output_dir, country, country_index, product_list, matrix)

    return result


def export_sdv_comparison_table(
    countries: list,
    clean_csv_path: str | Path,
    img_path: str | Path | None = None,
) -> None:
    """Color-coded SDV comparison table matching the original Spring2026 report format.

    Rows   = all product groups, ranked by opportunity gain (descending) per country.
    Columns = each country in `countries`.
    Colors  : dark blue (#6d9eeb) = OG > 0, cyan (#00ffff) = OG == 0, white = OG < 0.

    Args:
        countries      : ordered list of country names to display as columns
        clean_csv_path : path to the clean CSV for the analysis year
        img_path       : if given, save styled PNG here
    """
    import dataframe_image as dfi

    df = pd.read_csv(clean_csv_path)
    matrix = df_to_matrix(df)

    country_list, product_list, mcp, product_sum, country_sum = compute_mcp(matrix)
    mpp = compute_mpp(mcp)
    pci = compute_pci(mpp)
    proximity = compute_proximity(mcp, product_sum)
    distance = compute_distance(mcp, proximity)
    og = compute_opportunity_gain(mcp, proximity, pci, distance)

    name_cols: dict[str, list] = {}
    og_cols: dict[str, list] = {}
    for country in countries:
        if country not in country_list:
            continue
        idx = country_list.index(country)
        pairs = sorted(
            zip(product_list, og[idx]),
            key=lambda x: x[1],
            reverse=True,
        )
        name_cols[country] = [p for p, _ in pairs]
        og_cols[country]   = [v for _, v in pairs]

    if not name_cols:
        return

    df_names = pd.DataFrame(name_cols)
    df_og    = pd.DataFrame(og_cols)

    def _color_row(row):
        return [
            "background-color: #6d9eeb" if df_og.loc[row.name, col] > 0
            else "background-color: #00ffff" if df_og.loc[row.name, col] == 0
            else ""
            for col in df_og.columns
        ]

    styled = (
        df_names.style
        .apply(_color_row, axis=1)
        .set_table_styles([
            {"selector": "th",
             "props": [("background-color", "#4a4a4a"),
                       ("color", "white"),
                       ("font-weight", "bold"),
                       ("text-align", "center"),
                       ("font-family", "Times New Roman"),
                       ("padding", "5px 10px")]},
            {"selector": "td",
             "props": [("font-family", "Times New Roman"),
                       ("text-align", "center"),
                       ("padding", "4px 10px"),
                       ("font-size", "11px")]},
        ])
        .hide(axis="index")
    )

    if img_path:
        Path(img_path).parent.mkdir(parents=True, exist_ok=True)
        dfi.export(styled, str(img_path), table_conversion="matplotlib")
        print(f"SDV comparison table PNG saved to {img_path}")


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    _src = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(_src))
    _root = _src.parent

    csv_path = str(_root / "data/clean/2023_clean.csv")
    print(f"Loading {csv_path} …")

    result = sdv_and_sids("Vietnam", 2023, csv_path)

    if not result:
        print("Country not found in dataset.")
        sys.exit(1)

    for key in ("sdv_leading", "sdv_peers", "sids"):
        print(f"\nTop 5 {key}:")
        for name, score in result[key][:5]:
            print(f"  {name}: {score:.6f}")
