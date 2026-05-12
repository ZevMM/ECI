"""
analysis/rid.py — Relative Industry Distance (RID) / ADI analysis.

STATUS: STUB — functions below raise NotImplementedError.
See REFACTOR_PLAN.md §3.1 for full implementation notes.

Background
----------
RID[c, p] = Distance_future[c, p] - Distance_current[c, p]

A negative RID means country c is moving *closer* to product p's neighbourhood
(i.e., getting better at it).  A positive RID means moving farther away.

The computation uses two time periods:
  - "current": the most recent year's clean matrix
  - "future": one year earlier (used as the comparison baseline in the notebook)

Source notebook cells: 53, 54, 55, 57, 59, 61
"""

from pathlib import Path

import numpy as np
import pandas as pd

from metrics.complexity import compute_mcp
from metrics.proximity import compute_proximity, compute_distance
from utils.io import df_to_matrix


def compute_rid(
    df_current: pd.DataFrame,
    country_list: list,
    distance_current: list,
) -> tuple[dict, list, list]:
    """Compute the Relative Industry Distance for all countries.

    Args:
        df_current    : clean DataFrame for the *comparison* year (one year earlier
                        than the main analysis year; called df_middle / df2 in the
                        notebook).  Rows = countries, cols = product categories.
        country_list  : country names from compute_mcp() for the main year.
        distance_current: distance matrix from compute_distance() for the main year.

    Returns:
        rid           : {country_name: np.array(n_products,)} — positive = moving away
        country_list2 : country list from the comparison-year MCP
        product_list2 : product list from the comparison-year MCP
    """
    matrix2 = df_to_matrix(df_current)
    country_list2, product_list2, mcp2, ps2, _ = compute_mcp(matrix2)
    prox2 = compute_proximity(mcp2, ps2)
    dist2 = compute_distance(mcp2, prox2)

    rid = {}
    for i, c in enumerate(country_list):
        if c in country_list2:
            j = country_list2.index(c)
            rid[c] = np.array(dist2[j]) - np.array(distance_current[i])
            
    return rid, country_list2, product_list2


def export_rid_table(
    rid: dict,
    product_list: list,
    countries: list,
    sort_by: str | None = None,
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    """Build a styled RID table and optionally export to Excel.

    Args:
        rid         : dict from compute_rid()
        product_list: product/category names
        countries   : list of country names to include as columns
        sort_by     : country name to sort rows by (ascending RID); defaults to
                      first country in `countries`
        output_path : if given, write an .xlsx file here

    Returns: DataFrame with columns ['Category'] + [country + ' RID' for each country]

    Source cells: 55, 57, 59, 61.
    Note: the notebook exports styled tables via dataframe_image (dfi.export).
    That requires either Chromium (headless) or table_conversion='matplotlib'.
    """
    df_ = pd.DataFrame()
    df_['Category'] = product_list
    for country in countries:
        if country in rid:
            df_[country + ' RID'] = rid[country]

    if sort_by is None:
        sort_by = countries[0]
    df_.sort_values(by=sort_by + ' RID', inplace=True)

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df_.to_excel(output_path, index=True)

        import dataframe_image as dfi
        styled = (
            df_.style
            .apply(
                lambda x: ['background-color: lightgrey' if i % 2 == 1 else '' for i in range(len(x))],
                axis=0,
            )
            .set_table_styles([
                {'selector': 'th',
                 'props': [('background-color', 'darkgrey'),
                           ('color', 'white'),
                           ('font-weight', 'bold'),
                           ('text-align', 'center'),
                           ('font-family', 'Times New Roman')]},
                {'selector': 'td',
                 'props': [('font-family', 'Times New Roman')]},
            ])
        )
        dfi.export(styled, str(output_path).replace('.xlsx', '.png'), table_conversion='matplotlib')

    return df_


if __name__ == "__main__":
    import sys
    _src = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(_src))
    _root = _src.parent

    df_main = pd.read_csv(_root / "data/clean/2023_clean.csv")
    df_comp = pd.read_csv(_root / "data/clean/2022_clean.csv")
    matrix = df_to_matrix(df_main)
    country_list, _, mcp, product_sum, _ = compute_mcp(matrix)
    proximity = compute_proximity(mcp, product_sum)
    distance = compute_distance(mcp, proximity)
    rid, cl2, pl2 = compute_rid(df_comp, country_list, distance)
    print(f"RID computed for {len(rid)} countries, {len(pl2)} products")
    if "Vietnam" in rid:
        print(f"Vietnam RID across all products:")
        for product, value in zip(pl2, rid["Vietnam"]):
            print(f"  {product}: {value:.6f}")
    else:
        available = list(rid.keys())
        vn_matches = [c for c in available if "viet" in c.lower() or "vn" in c.lower()]
        print(f"'Vietnam' not found. Possible matches: {vn_matches or available[:10]}")
