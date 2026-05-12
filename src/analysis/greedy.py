"""
analysis/greedy.py — Two-Step Greedy Budget Allocation algorithm.

Background
----------
Given a country's export portfolio and a budget (as a % of total exports),
the greedy algorithm allocates incremental investment across product categories
to maximise the resulting ECI gain.  The "two-step" variant evaluates two
possible paths at each iteration and selects the one with higher ECI gain.

Runtime: each iteration requires ~5 metric recomputations (vectorised).
~30 iterations × 4 budget levels ≈ minutes, not the 15–25 min of the original
brute-force notebook loop.

Source notebook cells: 121 (two_step_greedy), 127–130 (running at 5/10/15/20%)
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
from metrics.opportunity import (
    compute_opportunity_gain,
    compute_marginal_opportunity_gain,
)


def two_step_greedy(
    country: str,
    matrix: list,
    num_parts: int,
    budget_pct: float,
) -> tuple[list, list, list]:
    """Run the two-step greedy budget allocation for one country and budget level.

    Args:
        country    : canonical country name (see utils.names)
        matrix     : data matrix from utils.io.df_to_matrix() for the target year
        num_parts  : number of budget increments (e.g. 30 for 30 steps)
        budget_pct : budget as percentage of total exports (e.g. 5.0 for 5%)

    Returns:
        improvement_index      : list of product indices (0-based) chosen at each step
        improvement_percentage : list of cumulative budget percentages at each step
        eci_increment          : list of ECI values after each step
    """
    # Step 1 — find country row and total exports
    country_index = None
    for i in range(1, len(matrix)):
        if matrix[i][0] == country:
            country_index = i
            total_export = sum(matrix[i][1:])
            break
    if country_index is None:
        raise ValueError(f"Country '{country}' not found in matrix")

    # Step 2 — budget and per-step share
    budget = (budget_pct / 100) * total_export
    share = budget / num_parts

    # Step 3 — lock the Weapons column at its original value
    weapon_idx = matrix[0].index('Weapons')
    weapon_value = matrix[country_index][weapon_idx]

    # Step 4 — initial metrics on the original matrix
    _, _, mcp, product_sum, country_sum = compute_mcp(matrix)
    mcc = compute_mcc(mcp)
    eci = compute_eci(mcc)
    mpp = compute_mpp(mcp)
    pci = compute_pci(mpp)
    proximity = compute_proximity(mcp, product_sum)
    distance = compute_distance(mcp, proximity)
    last_eci = eci[country_index - 1]

    # Step 5 — initialise tracking structures
    improved_matrix = copy.deepcopy(matrix)
    total = 0
    improvement_index = []
    improvement_percentage = [0]
    eci_increment = [last_eci]

    # Step 6 — greedy loop
    while total + 200 < budget:
        # Recompute all metrics on the current best matrix
        _, _, mcp, product_sum, country_sum = compute_mcp(improved_matrix)
        mcc = compute_mcc(mcp)
        mpp = compute_mpp(mcp)
        pci = compute_pci(mpp)
        proximity = compute_proximity(mcp, product_sum)
        distance = compute_distance(mcp, proximity)

        opportunity_gain = compute_opportunity_gain(mcp, proximity, pci, distance)
        marginal_og = compute_marginal_opportunity_gain(
            mcp, opportunity_gain, country_sum, product_sum, improved_matrix
        )

        # Mask already-exported products so they are ineligible
        not_exported = np.array(mcp[country_index - 1]) == 0

        # Path 1: invest in product with highest opportunity_gain
        og_row = np.where(not_exported, opportunity_gain[country_index - 1], -np.inf)
        j1 = int(np.argmax(og_row))

        # Path 2: invest in product with highest marginal_opportunity_gain
        mog_row = np.where(not_exported, marginal_og[country_index - 1], -np.inf)
        j2 = int(np.argmax(mog_row))

        # Evaluate ECI resulting from each path
        matrix_copy1 = copy.deepcopy(improved_matrix)
        matrix_copy1[country_index][j1 + 1] += share
        matrix_copy1[country_index][weapon_idx] = weapon_value

        matrix_copy2 = copy.deepcopy(improved_matrix)
        matrix_copy2[country_index][j2 + 1] += share
        matrix_copy2[country_index][weapon_idx] = weapon_value

        _, _, mcp1, _, _ = compute_mcp(matrix_copy1)
        new_eci_1 = compute_eci(compute_mcc(mcp1))[country_index - 1]

        _, _, mcp2, _, _ = compute_mcp(matrix_copy2)
        new_eci_2 = compute_eci(compute_mcc(mcp2))[country_index - 1]

        # Choose the path with higher resulting ECI
        if new_eci_1 >= new_eci_2:
            winning_j = j1
            winning_eci = new_eci_1
            improved_matrix = matrix_copy1
        else:
            winning_j = j2
            winning_eci = new_eci_2
            improved_matrix = matrix_copy2

        total += share
        improvement_index.append(winning_j)
        improvement_percentage.append(total / budget * 100)
        eci_increment.append(winning_eci)

    return improvement_index, improvement_percentage, eci_increment


def run_greedy_all_budgets(
    country: str,
    matrix: list,
    budget_pcts: list[float] | None = None,
    num_parts: int = 30,
) -> tuple[list, list, list]:
    """Run two_step_greedy for multiple budget percentages.

    Args:
        budget_pcts: list of budget percentages, defaults to [5, 10, 15, 20]

    Returns:
        all_allocations   : list of improvement_index lists (one per budget level)
        all_percentages   : list of percentage lists (one per budget level)
        all_eci_increments: list of ECI increment lists (one per budget level)

    Source: cells 127–130.
    """
    if budget_pcts is None:
        budget_pcts = [5, 10, 15, 20]

    all_allocations = []
    all_percentages = []
    all_eci_increments = []

    for pct in budget_pcts:
        idx, pcts, eci = two_step_greedy(country, matrix, num_parts, pct)
        all_allocations.append(idx)
        all_percentages.append(pcts)
        all_eci_increments.append(eci)

    return all_allocations, all_percentages, all_eci_increments


if __name__ == "__main__":
    import sys

    # Add src/ to path so sibling packages resolve correctly
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

    from utils.io import df_to_matrix

    _root = Path(__file__).resolve().parent.parent.parent
    _csv = _root / "data" / "clean" / "2023_clean.csv"

    print(f"Loading matrix from {_csv} ...")
    _matrix = df_to_matrix(pd.read_csv(_csv))

    print("Running run_greedy_all_budgets for Vietnam ...")
    _, _, _eci_increments = run_greedy_all_budgets("Vietnam", _matrix)

    for _pct, _eci in zip([5, 10, 15, 20], _eci_increments):
        print(f"Budget {_pct:2d}%: final ECI = {_eci[-1]:.4f}")
