import copy
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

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
) -> None:
    """Plot ECI sensitivity for positive and negative shocks across industries."""
    pos_shocks = np.arange(0, 3, 0.1)    # 0% to +300%
    neg_shocks = np.arange(0, -1, -0.02) # 0% to -100%

    shock_configs = [
        (pos_shocks, "Positive", 1),
        (neg_shocks, "Negative", -1)
    ]

    for shocks, title_suffix, x_multiplier in shock_configs:
        fig = go.Figure()
        
        for industry in industries:
            try:
                x, y = shock_coefficient(matrix, country_name, industry, shocks)
                fig.add_scatter(x=x_multiplier * x, y=y, name=industry)
            except ValueError as e:
                print(f"Skipping industry {industry}: {e}")

        fig.update_layout(
            title=f"{country_name} ({title_suffix} Shocking)",
            xaxis_title="Shock Multiplier",
            yaxis_title="ECI",
            font=dict(family="Times New Roman")
        )
        
        fig.show()
        
        if output_dir:
            out_path = Path(output_dir)
            out_path.mkdir(parents=True, exist_ok=True)
            filename = f"{country_name}_sensitivity_{title_suffix.lower()}.png"
            fig.write_image(str(out_path / filename), engine="kaleido")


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
    from utils.io import df_to_matrix

    # Smoke test data
    data_path = "data/clean/2023_clean.csv"
    if not os.path.exists(data_path):
        os.makedirs(os.path.dirname(data_path), exist_ok=True)
        # Create dummy data if not exists
        df = pd.DataFrame({
            'Country': ['Vietnam', 'China', 'USA', 'Japan', 'Germany'],
            'Category1': [100, 200, 300, 400, 500],
            'Category2': [50, 150, 250, 350, 450],
            'Category3': [10, 20, 30, 40, 50]
        })
        df.to_csv(data_path, index=False)
        print(f"Created dummy data at {data_path}")

    df_clean = pd.read_csv(data_path)
    matrix = df_to_matrix(df_clean)
    
    country = "Vietnam"
    print(f"=== Sensitivity Analysis for {country} ===")
    
    top_3 = get_top_sensitive_industries(matrix, country, n=3, shock_pct=0.1)
    print(f"Top 3 sensitive industries for {country}:")
    for ind, delta in top_3:
        print(f"  - {ind}: delta ECI = {delta:.4f}")
        
    top_industries = [t[0] for t in top_3]
    sensitivity_graphs(matrix, country, top_industries)
