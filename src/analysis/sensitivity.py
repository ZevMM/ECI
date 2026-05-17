import copy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from metrics.complexity import compute_mcp, compute_mcc, compute_eci


def compute_eci_for_country(matrix: list, country_name: str) -> float:
    """Compute the ECI for a single country from a matrix."""
    country_list, _, mcp, _, _ = compute_mcp(matrix)
    mcc = compute_mcc(mcp)
    eci = compute_eci(mcc)

    if country_name not in country_list:
        raise ValueError(f"Country {country_name} not found in matrix.")

    idx = country_list.index(country_name)
    return eci[idx]


def shock_coefficient(
    matrix: list,
    country_name: str,
    industry_name: str,
    shock_multipliers: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute ECI across a range of shocks to one industry."""
    country_list = [matrix[i][0] for i in range(1, len(matrix))]
    if country_name not in country_list:
        raise ValueError(f"Country {country_name} not found in matrix.")

    ind = country_list.index(country_name) + 1

    header = matrix[0]
    if industry_name not in header:
        raise ValueError(f"Industry {industry_name} not found in header.")

    indc = header.index(industry_name)

    results = []
    for m in shock_multipliers:
        raw = copy.deepcopy(matrix)
        raw[ind][indc] *= (1 + m)
        results.append(compute_eci_for_country(raw, country_name))

    return shock_multipliers, np.array(results)


def sensitivity_graphs(
    matrix: list,
    country_name: str,
    industries: list[str],
    output_dir: str | None = None,
    img_pos_path: str | Path | None = None,
    img_neg_path: str | Path | None = None,
) -> tuple[str, str, str]:
    """Plot ECI sensitivity for positive and negative shocks across industries.

    Saves two matplotlib PNGs (positive shocks, negative shocks) to output_dir
    and/or the explicit img_*_path locations.

    Returns:
        pos_trend   : "increases" | "decreases" — ECI direction under positive shock
        neg_trend   : "upward" | "downward" — ECI direction under negative shock
        industry_4  : name of the most-sensitive industry (top of the list)
    """
    pos_shocks = np.arange(0, 3.1, 0.1)    # 0 % to +300 %
    neg_shocks = np.arange(0, -1.02, -0.02)  # 0 % to -100 %

    all_pos: dict[str, np.ndarray] = {}
    all_neg: dict[str, np.ndarray] = {}

    for industry in industries:
        try:
            _, pos_y = shock_coefficient(matrix, country_name, industry, pos_shocks)
            all_pos[industry] = pos_y
        except ValueError as e:
            print(f"Skipping industry {industry} (pos): {e}")
        try:
            _, neg_y = shock_coefficient(matrix, country_name, industry, neg_shocks)
            all_neg[industry] = neg_y
        except ValueError as e:
            print(f"Skipping industry {industry} (neg): {e}")

    def _save(fig: plt.Figure, output_dir_path: str | None, suffix: str, img_path) -> None:
        if output_dir_path:
            out = Path(output_dir_path)
            out.mkdir(parents=True, exist_ok=True)
            fig.savefig(str(out / f"{country_name}_sensitivity_{suffix}.png"), bbox_inches="tight")
        if img_path:
            Path(img_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(str(img_path), bbox_inches="tight")
        plt.close(fig)

    # Positive shock plot
    fig_pos, ax_pos = plt.subplots(figsize=(10, 6))
    for industry, y in all_pos.items():
        ax_pos.plot(pos_shocks * 100, y, label=industry)
    ax_pos.set_xlabel("Shock Multiplier (%)")
    ax_pos.set_ylabel("ECI")
    ax_pos.legend(fontsize=8)
    ax_pos.grid(True)
    _save(fig_pos, output_dir, "positive", img_pos_path)

    # Negative shock plot
    fig_neg, ax_neg = plt.subplots(figsize=(10, 6))
    for industry, y in all_neg.items():
        ax_neg.plot(-neg_shocks * 100, y, label=industry)
    ax_neg.set_xlabel("Shock Multiplier (%)")
    ax_neg.set_ylabel("ECI")
    ax_neg.legend(fontsize=8)
    ax_neg.grid(True)
    _save(fig_neg, output_dir, "negative", img_neg_path)

    # Trend labels: compare final ECI vs initial for the top industry
    industry_4 = industries[0] if industries else ""

    pos_trend = "unknown"
    if all_pos and industry_4 in all_pos:
        y = all_pos[industry_4]
        pos_trend = "increases" if y[-1] > y[0] else "decreases"

    neg_trend = "unknown"
    if all_neg and industry_4 in all_neg:
        y = all_neg[industry_4]
        neg_trend = "upward" if y[-1] > y[0] else "downward"

    return pos_trend, neg_trend, industry_4


def get_top_sensitive_industries(
    matrix: list,
    country_name: str,
    n: int = 5,
    shock_pct: float = 0.1,
) -> list[tuple[str, float]]:
    """Return the N industries whose +shock_pct increase changes ECI the most."""
    baseline = compute_eci_for_country(matrix, country_name)

    deltas = []
    industries = matrix[0][1:]  # skip 'Country' header

    for industry in industries:
        try:
            _, eci_vals = shock_coefficient(matrix, country_name, industry, np.array([shock_pct]))
            delta = abs(eci_vals[0] - baseline)
            deltas.append((industry, delta))
        except ValueError:
            continue

    return sorted(deltas, key=lambda x: x[1], reverse=True)[:n]


if __name__ == "__main__":
    import os
    import sys
    from pathlib import Path as _P
    sys.path.insert(0, str(_P(__file__).resolve().parent.parent))
    from utils.io import df_to_matrix

    data_path = "data/clean/2023_clean.csv"
    df_clean = pd.read_csv(data_path)
    matrix = df_to_matrix(df_clean)

    country = "Vietnam"
    top_3 = get_top_sensitive_industries(matrix, country, n=3, shock_pct=0.1)
    print(f"Top 3 sensitive industries for {country}:")
    for ind, delta in top_3:
        print(f"  - {ind}: delta ECI = {delta:.4f}")

    top_industries = [t[0] for t in top_3]
    pos_trend, neg_trend, industry_4 = sensitivity_graphs(matrix, country, top_industries)
    print(f"pos_trend={pos_trend}, neg_trend={neg_trend}, industry_4={industry_4}")
