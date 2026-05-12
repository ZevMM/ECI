"""
analysis/soi.py — Structural Optimality Index (SOI).

STATUS: STUB — functions below raise NotImplementedError.
See REFACTOR_PLAN.md §3.2 for full implementation notes.

Background
----------
SOI measures how well a country's export growth is aligned with the theoretical
opportunity landscape predicted by the ECI framework.  It is computed as the
adjusted R² of an OLS regression:

    dependent   ~ independent

where the two variables differ by SOI variant:
  - SOI-ADI:     dependent = ADI/RID vector, independent = opportunity_gain vector
  - SOI-OppGain: dependent = opp_gain (year t+1), independent = opp_gain (year t)
  - SOI-Exp:     dependent = change in export values, independent = opp_gain

Source notebook cells: 75–91 (SOI-ADI), 77 (SOI-OppGain), 78 (SOI-Exp)
"""

import csv
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf


def compute_soi_adi(
    rid: dict,
    country_list: list,
    product_list: list,
    country_list2: list,
    product_list2: list,
    opportunity_gain: np.ndarray,
    output_path: str | None = None,
) -> dict:
    """Compute SOI-ADI for all countries present in both lists.

    SOI[c] = adjusted R² of OLS:  rid[c] ~ opportunity_gain[c]

    Args:
        rid              : {country: np.array} from analysis.rid.compute_rid()
        country_list     : country list from compute_mcp (main year)
        product_list     : product list from compute_mcp (main year)
        country_list2    : country list from compute_mcp (comparison year)
        product_list2    : product list from comparison year (must match product_list)
        opportunity_gain : np.array (n_countries, n_products) from metrics.opportunity
        output_path      : if given, write SOI values to a CSV here

    Returns: {country_name: soi_r2_adjusted}
    """
    if len(product_list) != len(product_list2):
        print("Product list lengths do not match. Skipping SOI computation.")
        return {}

    soi = {}
    for i, c in enumerate(country_list):
        if c not in country_list2:
            continue
        
        # Regression: dependent = rid[c], independent = opportunity_gain[i]
        dependent = rid[c]
        independent = opportunity_gain[i]
        
        dfs = pd.DataFrame({"I": independent, "D": dependent})
        model = smf.ols("D ~ I", data=dfs).fit()
        soi[c] = model.rsquared_adj

    if output_path:
        with open(output_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Country", "SOI"])
            for c, val in soi.items():
                writer.writerow([c, val])

    return soi


def compute_soi_oppgain(
    country_list: list,
    product_list: list,
    country_list2: list,
    product_list2: list,
    opportunity_gain: np.ndarray,
    opportunity_gain2: np.ndarray,
    output_path: str | None = None,
) -> dict:
    """Compute SOI using two years of opportunity gain as regressor/regressand.

    SOI[c] = adjusted R² of OLS:  opp_gain2[c] ~ opp_gain[c]
    """
    if len(product_list) != len(product_list2):
        print("Product list lengths do not match. Skipping SOI computation.")
        return {}

    soi = {}
    # Use indices for both to match properly
    country_to_idx2 = {c: idx for idx, c in enumerate(country_list2)}

    for i, c in enumerate(country_list):
        if c not in country_to_idx2:
            continue
        
        j = country_to_idx2[c]
        
        independent = opportunity_gain[i]
        dependent = opportunity_gain2[j]
        
        dfs = pd.DataFrame({"I": independent, "D": dependent})
        model = smf.ols("D ~ I", data=dfs).fit()
        soi[c] = model.rsquared_adj

    if output_path:
        with open(output_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Country", "SOI"])
            for c, val in soi.items():
                writer.writerow([c, val])

    return soi


def compute_soi_exp(
    country_list: list,
    product_list: list,
    country_list2: list,
    product_list2: list,
    opportunity_gain: np.ndarray,
    exp_change: pd.DataFrame,
    output_path: str | None = None,
) -> dict:
    """Compute SOI using export change as the dependent variable.

    SOI[c] = adjusted R² of OLS:  exp_change[c] ~ opp_gain[c]
    """
    if len(product_list) != len(product_list2):
        print("Product list lengths do not match. Skipping SOI computation.")
        return {}

    soi = {}
    for i, c in enumerate(country_list):
        if c not in country_list2 or c not in exp_change.index:
            continue
        
        independent = opportunity_gain[i]
        dependent = exp_change.loc[c, :].values
        
        dfs = pd.DataFrame({"I": independent, "D": dependent})
        model = smf.ols("D ~ I", data=dfs).fit()
        soi[c] = model.rsquared_adj

    if output_path:
        with open(output_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Country", "SOI"])
            for c, val in soi.items():
                writer.writerow([c, val])

    return soi


def soi_percentile_label(soi_value: float, sorted_soi: list) -> str:
    """Return a qualitative label ('high' / 'medium' / 'low') for a country's SOI rank.

    sorted_soi is a list of (country, soi) tuples sorted ascending.
    """
    # Find the rank of the entry matching soi_value
    # Note: if there are multiple countries with the same SOI value,
    # this will find the first one.
    rank = -1
    for i, (country, val) in enumerate(sorted_soi):
        if val == soi_value:
            rank = i + 1
            break
    
    if rank == -1:
        return "unknown"

    pctile = rank / len(sorted_soi)
    if pctile < 0.25:
        return "low"
    if pctile > 0.75:
        return "high"
    return "medium"


def soi_scatter_plot(
    country: str,
    rid: dict,
    country_list: list,
    product_list: list,
    country_list2: list,
    product_list2: list,
    opportunity_gain: np.ndarray,
) -> None:
    """Scatter plot of opportunity_gain vs RID for one country."""
    if country not in rid or country not in country_list:
        print(f"Country {country} not found in rid or country_list.")
        return

    i = country_list.index(country)
    independent = opportunity_gain[i]
    dependent = rid[country]

    plt.figure(figsize=(10, 6))
    plt.scatter(independent, dependent)
    plt.xlabel("Opportunity Gain")
    plt.ylabel("RID")
    plt.title(f"SOI Scatter Plot for {country}")
    plt.grid(True)
    plt.show()


if __name__ == "__main__":
    import os
    from metrics.complexity import compute_mcp, compute_mcc, compute_mpp, compute_eci, compute_pci
    from metrics.proximity import compute_proximity, compute_distance
    from metrics.opportunity import compute_opportunity_gain
    from utils.io import df_to_matrix
    from analysis.rid import compute_rid

    # Smoke test: 2023 clean data
    data_path = "data/clean/2023_clean.csv"
    if os.path.exists(data_path):
        df_main = pd.read_csv(data_path)
        # Using 2022 as comparison if it exists, otherwise same as 2023
        comp_path = "data/clean/2022_clean.csv"
        if os.path.exists(comp_path):
            df_comp = pd.read_csv(comp_path)
        else:
            df_comp = df_main

        matrix = df_to_matrix(df_main)
        country_list, product_list, mcp, ps, cs = compute_mcp(matrix)
        
        mcc = compute_mcc(mcp)
        eci = compute_eci(mcc)
        
        mpp = compute_mpp(mcp)
        pci = compute_pci(mpp)
        
        # Note: ps from compute_mcp is total exports. 
        # compute_proximity expects ubiquity. 
        ubiquity = np.array(mcp).sum(axis=0).tolist()
        prox = compute_proximity(mcp, ubiquity)
        dist = compute_distance(mcp, prox)
        
        opp_gain = compute_opportunity_gain(mcp, prox, pci, dist)

        rid_dict, cl2, pl2 = compute_rid(df_comp, country_list, dist)
        
        soi_adi = compute_soi_adi(
            rid_dict, country_list, product_list, cl2, pl2, opp_gain
        )
        
        if "Vietnam" in soi_adi:
            print(f"SOI for Vietnam: {soi_adi['Vietnam']}")
        else:
            print("Vietnam not found in SOI results.")
            if soi_adi:
                first_country = list(soi_adi.keys())[0]
                print(f"SOI for {first_country}: {soi_adi[first_country]}")
            else:
                print("No SOI results computed.")
    else:
        print(f"File {data_path} not found. Skipping smoke test.")
