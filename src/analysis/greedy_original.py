"""
analysis/greedy_original.py — Original two-path greedy algorithm (reference implementation).

This is the unmodified algorithm from the source notebook (cells 121, 127–130).
It evaluates TWO candidate products per iteration:
  - max OG  (Opportunity Gain)
  - max MOG (Marginal Opportunity Gain)
and runs a full ECI recomputation for each to pick the true winner.

Cost: 3 eigendecompositions per iteration (current ECI + two candidate evaluations).

Used only for validation against greedy.py (the optimised version).
Do NOT edit — this is the reference baseline.
"""

import copy
from pathlib import Path

import numpy as np
import pandas as pd

from metrics.complexity import (
    compute_mcp,
    compute_mcc,
    compute_eci,
    compute_mpp,
    compute_pci,
)
from metrics.proximity import compute_proximity, compute_distance
from metrics.opportunity import compute_opportunity_gain, compute_marginal_opportunity_gain


def two_step_greedy_original(
    country: str,
    matrix: list,
    num_parts: int,
    budget_pct: float,
) -> tuple[list, list, list]:
    """Original two-path greedy: evaluate both max-OG and max-MOG each iteration."""
    country_index = None
    for i in range(1, len(matrix)):
        if matrix[i][0] == country:
            country_index = i
            total_export = sum(matrix[i][1:])
            break
    if country_index is None:
        raise ValueError(f"Country '{country}' not found in matrix")

    budget = (budget_pct / 100) * total_export
    share = budget / num_parts

    weapon_idx = matrix[0].index('Weapons')
    weapon_value = matrix[country_index][weapon_idx]

    _, _, mcp, _, _ = compute_mcp(matrix)
    mcc = compute_mcc(mcp)
    eci = compute_eci(mcc)
    last_eci = eci[country_index - 1]

    improved_matrix = copy.deepcopy(matrix)
    total = 0
    improvement_index = []
    improvement_percentage = [0]
    eci_increment = [last_eci]

    while total + 200 < budget:
        _, _, mcp, product_sum, country_sum = compute_mcp(improved_matrix)
        mcc = compute_mcc(mcp)
        mpp = compute_mpp(mcp)
        pci = compute_pci(mpp)
        proximity = compute_proximity(mcp, product_sum)
        distance = compute_distance(mcp, proximity)

        opportunity_gain = compute_opportunity_gain(mcp, proximity, pci, distance)
        marginal_opportunity_gain = compute_marginal_opportunity_gain(
            mcp, opportunity_gain, country_sum, product_sum, improved_matrix
        )
        current_eci = compute_eci(mcc)[country_index - 1]

        not_exported = np.array(mcp[country_index - 1]) == 0

        # Candidate 1: product with highest Opportunity Gain
        og_row = np.where(not_exported, opportunity_gain[country_index - 1], -np.inf)
        candidate_og = int(np.argmax(og_row))

        # Candidate 2: product with highest Marginal Opportunity Gain
        mog_row = np.where(not_exported, marginal_opportunity_gain[country_index - 1], -np.inf)
        candidate_mog = int(np.argmax(mog_row))

        # Evaluate OG candidate via full ECI recomputation
        mc1 = copy.deepcopy(improved_matrix)
        mc1[country_index][candidate_og + 1] += share
        mc1[country_index][weapon_idx] = weapon_value
        _, _, mcp1, _, _ = compute_mcp(mc1)
        eci1 = compute_eci(compute_mcc(mcp1))[country_index - 1]

        # Evaluate MOG candidate via full ECI recomputation
        mc2 = copy.deepcopy(improved_matrix)
        mc2[country_index][candidate_mog + 1] += share
        mc2[country_index][weapon_idx] = weapon_value
        _, _, mcp2, _, _ = compute_mcp(mc2)
        eci2 = compute_eci(compute_mcc(mcp2))[country_index - 1]

        winning_j = candidate_og if eci1 >= eci2 else candidate_mog

        improved_matrix[country_index][winning_j + 1] += share
        improved_matrix[country_index][weapon_idx] = weapon_value

        total += share
        improvement_index.append(winning_j)
        improvement_percentage.append(total / budget * 100)
        eci_increment.append(current_eci)

    _, _, mcp_f, _, _ = compute_mcp(improved_matrix)
    eci_increment[-1] = compute_eci(compute_mcc(mcp_f))[country_index - 1]

    return improvement_index, improvement_percentage, eci_increment


def run_greedy_original_all_budgets(
    country: str,
    matrix: list,
    budget_pcts: list[float] | None = None,
    num_parts: int = 30,
) -> tuple[list, list, list]:
    """Run the original greedy for multiple budget levels (sequential)."""
    if budget_pcts is None:
        budget_pcts = [5, 10, 15, 20]

    results = [two_step_greedy_original(country, matrix, num_parts, pct) for pct in budget_pcts]

    return (
        [r[0] for r in results],
        [r[1] for r in results],
        [r[2] for r in results],
    )


if __name__ == "__main__":
    import sys
    import time

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

    from utils.io import df_to_matrix
    from analysis.greedy import run_greedy_all_budgets as run_optimised

    _root = Path(__file__).resolve().parent.parent.parent
    _csv  = _root / "data" / "clean" / "2023_clean.csv"
    _out  = _root / "results" / "greedy_comparison.xlsx"

    print(f"Loading matrix from {_csv} ...")
    _matrix = df_to_matrix(pd.read_csv(_csv))

    COUNTRY   = "Vietnam"
    NUM_PARTS = 10
    BUDGETS   = [5, 10, 15, 20]

    print(f"\nRunning ORIGINAL greedy for {COUNTRY} (num_parts={NUM_PARTS}) ...")
    t0 = time.time()
    _, orig_pct, orig_eci = run_greedy_original_all_budgets(COUNTRY, _matrix, BUDGETS, NUM_PARTS)
    orig_time = time.time() - t0
    print(f"  Done in {orig_time:.2f}s")

    print(f"\nRunning OPTIMISED greedy for {COUNTRY} (num_parts={NUM_PARTS}) ...")
    t0 = time.time()
    _, opt_pct, opt_eci = run_optimised(COUNTRY, _matrix, BUDGETS, NUM_PARTS)
    opt_time = time.time() - t0
    print(f"  Done in {opt_time:.2f}s")

    # Build comparison table
    rows = []
    for i, pct in enumerate(BUDGETS):
        orig_final = orig_eci[i][-1]
        opt_final  = opt_eci[i][-1]
        rows.append({
            "Budget": f"{pct}%",
            "Original final ECI":   round(orig_final, 6),
            "Optimised final ECI":  round(opt_final,  6),
            "Difference":           round(opt_final - orig_final, 6),
            "Diff %":               round(100 * abs(opt_final - orig_final) / max(abs(orig_final), 1e-9), 4),
        })

    df_cmp = pd.DataFrame(rows)
    print("\n--- Comparison ---")
    print(df_cmp.to_string(index=False))

    _out.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(_out, engine="openpyxl") as writer:
        df_cmp.to_excel(writer, sheet_name="Summary", index=False)

        # Per-budget ECI trajectory sheets
        for i, pct in enumerate(BUDGETS):
            steps = list(range(len(orig_eci[i])))
            df_traj = pd.DataFrame({
                "Step":           steps,
                "Budget spent %": orig_pct[i],
                "Original ECI":   orig_eci[i],
                "Optimised ECI":  opt_eci[i],
            })
            df_traj.to_excel(writer, sheet_name=f"Budget {pct}%", index=False)

    print(f"\nSaved comparison to {_out}")
