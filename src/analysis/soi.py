"""
analysis/soi.py — Structural Optimality Index (SOI).

SOI measures how well a country's export growth is aligned with the theoretical
opportunity landscape predicted by the ECI framework.  Computed as the adjusted R²
of an OLS regression: RID ~ opportunity_gain.
"""

import csv
from pathlib import Path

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


def soi_gdp_regression(
    soi: dict,
    gdp_range_dict: dict,
    img_path: str | Path | None = None,
    output_path: str | Path | None = None,
) -> dict:
    """Global scatter of SOI vs GDP growth across all countries, with OLS line.

    Replicates the original Spring2026 compute_regress() output (Figure 9).
    GDP growth = (last_year_GDP - first_year_GDP) / first_year_GDP.
    Only countries present in both soi and gdp_range_dict are included.

    Returns regression stats for jsonout:
        {[R^2], [R^2 adj], [F-Stat], [Prob], [nobs]}
    """
    soi_vals, gdp_vals = [], []
    for country, soi_val in soi.items():
        if country not in gdp_range_dict:
            continue
        series = gdp_range_dict[country]
        if len(series) < 2:
            continue
        try:
            gdp_first = float(series[0][1])
            gdp_last  = float(series[-1][1])
            if gdp_first == 0:
                continue
            soi_vals.append(soi_val)
            gdp_vals.append((gdp_last - gdp_first) / gdp_first)
        except (ValueError, IndexError):
            continue

    dfs   = pd.DataFrame({"SOI": soi_vals, "GDP": gdp_vals})
    model = smf.ols("GDP ~ SOI", data=dfs).fit()

    x_line = np.linspace(dfs["SOI"].min(), dfs["SOI"].max(), 200)
    y_line = model.params["Intercept"] + model.params["SOI"] * x_line

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(dfs["SOI"], dfs["GDP"], color="blue", alpha=0.6, s=40)
    ax.plot(x_line, y_line, color="red", linewidth=2)
    ax.set_xlabel("SOI", fontfamily="Times New Roman")
    ax.set_ylabel("% Growth in GDP", fontfamily="Times New Roman")
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontfamily("Times New Roman")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    for path in (img_path, output_path):
        if path:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(str(path), bbox_inches="tight")
    plt.close(fig)

    return {
        "[R^2]":     round(float(model.rsquared), 4),
        "[R^2 adj]": round(float(model.rsquared_adj), 4),
        "[F-Stat]":  round(float(model.fvalue), 4),
        "[Prob]":    round(float(model.f_pvalue), 4),
        "[nobs]":    int(model.nobs),
    }


def soi_scatter_plot(
    country: str,
    rid: dict,
    country_list: list,
    product_list: list,
    country_list2: list,
    product_list2: list,
    opportunity_gain: np.ndarray,
    img_path: str | Path | None = None,
    output_path: str | Path | None = None,
) -> tuple[str, str]:
    """Dual-axis bar/line chart of opportunity gain vs RID per product for one country.

    Left y-axis  (bars):  opportunity gain per product category
    Right y-axis (line):  RID per product category
    Products are sorted by opportunity gain (descending).

    Overinvested = RID < 0 (moving toward) AND OG below median (low opportunity).
    Underinvested = RID > 0 (moving away)  AND OG above median (high opportunity).

    Saves PNG to img_path and/or output_path.

    Returns:
        (overinvested, underinvested) — comma-separated product name strings for jsonout
    """
    if country not in rid or country not in country_list:
        print(f"Country {country} not found in rid or country_list.")
        return "", ""

    i = country_list.index(country)
    og_vals = np.array(opportunity_gain[i])
    rid_vals = np.array(rid[country])

    # Sort products by OG descending
    order = np.argsort(og_vals)[::-1]
    products_sorted = [product_list[k] for k in order]
    og_sorted = og_vals[order]
    rid_sorted = rid_vals[order]

    x = np.arange(len(products_sorted))

    fig, ax1 = plt.subplots(figsize=(12, 6))

    # Bars: opportunity gain
    ax1.bar(x, og_sorted, alpha=0.6, color="steelblue", label="Opportunity Gain")
    ax1.set_ylabel("Opportunity Gain", color="steelblue", fontfamily="Times New Roman")
    ax1.tick_params(axis="y", labelcolor="steelblue")
    ax1.set_xticks(x)
    ax1.set_xticklabels(products_sorted, rotation=45, ha="right", fontsize=7)

    # Line: RID
    ax2 = ax1.twinx()
    ax2.plot(x, rid_sorted, color="firebrick", linewidth=2, marker="o",
             markersize=5, label="RID")
    ax2.axhline(0, color="grey", linewidth=0.8, linestyle="--")
    ax2.set_ylabel("RID", color="firebrick", fontfamily="Times New Roman")
    ax2.tick_params(axis="y", labelcolor="firebrick")

    # Combine legends
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")

    fig.tight_layout()

    for path in (img_path, output_path):
        if path:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(str(path), bbox_inches="tight")
    plt.close(fig)

    # Positive RID = dist_comp > dist_main = moved CLOSER to product = improving.
    # Overinvested: improving (RID > 0) in low-opportunity (OG < median) sectors.
    # Underinvested: declining (RID < 0) in high-opportunity (OG > median) sectors.
    og_median = float(np.median(og_vals))
    overinvested_products = [
        product_list[k] for k in range(len(product_list))
        if rid_vals[k] > 0 and og_vals[k] < og_median
    ]
    underinvested_products = [
        product_list[k] for k in range(len(product_list))
        if rid_vals[k] < 0 and og_vals[k] > og_median
    ]

    return (
        ", ".join(overinvested_products) or "None",
        ", ".join(underinvested_products) or "None",
    )


if __name__ == "__main__":
    import os
    import sys
    from pathlib import Path as _P
    sys.path.insert(0, str(_P(__file__).resolve().parent.parent))

    from metrics.complexity import compute_mcp, compute_mcc, compute_mpp, compute_eci, compute_pci
    from metrics.proximity import compute_proximity, compute_distance
    from metrics.opportunity import compute_opportunity_gain
    from utils.io import df_to_matrix
    from analysis.rid import compute_rid

    data_path = "data/clean/2023_clean.csv"
    if os.path.exists(data_path):
        df_main = pd.read_csv(data_path)
        comp_path = "data/clean/2022_clean.csv"
        df_comp = pd.read_csv(comp_path) if os.path.exists(comp_path) else df_main

        matrix = df_to_matrix(df_main)
        country_list, product_list, mcp, ps, cs = compute_mcp(matrix)
        mcc = compute_mcc(mcp)
        eci = compute_eci(mcc)
        mpp = compute_mpp(mcp)
        pci = compute_pci(mpp)
        prox = compute_proximity(mcp, ps)
        dist = compute_distance(mcp, prox)
        opp_gain = compute_opportunity_gain(mcp, prox, pci, dist)

        rid_dict, cl2, pl2 = compute_rid(df_comp, country_list, dist)

        soi_adi = compute_soi_adi(rid_dict, country_list, product_list, cl2, pl2, opp_gain)

        target = "Vietnam" if "Vietnam" in soi_adi else list(soi_adi)[0]
        print(f"SOI for {target}: {soi_adi[target]:.4f}")

        reg_stats = soi_regression_plot(target, rid_dict, country_list, product_list, opp_gain)
        print("Regression stats:", reg_stats)

        over, under = soi_scatter_plot(
            target, rid_dict, country_list, product_list, cl2, pl2, opp_gain
        )
        print(f"Overinvested:  {over}")
        print(f"Underinvested: {under}")
    else:
        print(f"File {data_path} not found. Skipping smoke test.")
