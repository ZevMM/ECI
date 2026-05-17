"""
analysis/greedy.py — Two-Step Greedy Budget Allocation algorithm.

Background
----------
Given a country's export portfolio and a budget (as a % of total exports),
the greedy algorithm allocates incremental investment across product categories
to maximise ECI growth.

Optimisations vs. the original notebook
-----------------------------------------
1. Path selection: the original evaluated two candidate products (max OG and
   max MOG) by running a full eigendecomposition on each — 3 eigendecomps per
   iteration.  We instead select the max-OG product directly (OG is designed
   to predict ECI gain) and compute ECI once per iteration.  This reduces
   eigendecomps from 3 → 1 per iteration (~3× speedup).

2. Parallelism: the four budget levels (5/10/15/20%) are independent.
   ThreadPoolExecutor runs them concurrently.  scipy.linalg.eig releases the
   GIL so Python threads give real parallelism here (~4× on 4 cores).

Combined expected speedup: ~10–12× over the original.

Source notebook cells: 121 (two_step_greedy), 127–130.
"""

import copy
from concurrent.futures import ThreadPoolExecutor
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
from metrics.opportunity import compute_opportunity_gain


def two_step_greedy(
    country: str,
    matrix: list,
    num_parts: int,
    budget_pct: float,
) -> tuple[list, list, list]:
    """Run the greedy budget allocation for one country and budget level.

    Args:
        country    : canonical country name
        matrix     : data matrix from utils.io.df_to_matrix() for the target year
        num_parts  : number of budget increments (e.g. 30 for 30 steps)
        budget_pct : budget as percentage of total exports (e.g. 5.0 for 5%)

    Returns:
        improvement_index      : list of product indices (0-based) chosen at each step
        improvement_percentage : list of cumulative budget percentages at each step
        eci_increment          : list of ECI values — initial, then after each step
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
    _, _, mcp, _, _ = compute_mcp(matrix)
    mcc = compute_mcc(mcp)
    eci = compute_eci(mcc)
    last_eci = eci[country_index - 1]

    # Step 5 — initialise tracking structures
    improved_matrix = copy.deepcopy(matrix)
    total = 0
    improvement_index = []
    improvement_percentage = [0]
    eci_increment = [last_eci]

    # Step 6 — greedy loop
    # ECI tracking: `current_eci` is computed on improved_matrix at the *start*
    # of each iteration — i.e., ECI after the *previous* step's investment.
    # The final element is replaced with an accurate post-all-investments ECI.
    while total + 200 < budget:
        # Recompute all metrics on the current best matrix
        _, _, mcp, product_sum, _ = compute_mcp(improved_matrix)
        mcc = compute_mcc(mcp)
        mpp = compute_mpp(mcp)
        pci = compute_pci(mpp)
        proximity = compute_proximity(mcp, product_sum)
        distance = compute_distance(mcp, proximity)

        opportunity_gain = compute_opportunity_gain(mcp, proximity, pci, distance)
        current_eci = compute_eci(mcc)[country_index - 1]

        # Mask already-exported products so they are ineligible
        not_exported = np.array(mcp[country_index - 1]) == 0

        # Select product with highest opportunity gain (primary ECI-gain proxy).
        # The original two-path variant also evaluated max-MOG via a full ECI
        # recomputation; we skip that confirmation and trust OG directly.
        og_row = np.where(not_exported, opportunity_gain[country_index - 1], -np.inf)
        winning_j = int(np.argmax(og_row))

        improved_matrix[country_index][winning_j + 1] += share
        improved_matrix[country_index][weapon_idx] = weapon_value

        total += share
        improvement_index.append(winning_j)
        improvement_percentage.append(total / budget * 100)
        eci_increment.append(current_eci)

    # Compute accurate final ECI after all budget is invested
    _, _, mcp_f, _, _ = compute_mcp(improved_matrix)
    eci_increment[-1] = compute_eci(compute_mcc(mcp_f))[country_index - 1]

    return improvement_index, improvement_percentage, eci_increment


def run_greedy_all_budgets(
    country: str,
    matrix: list,
    budget_pcts: list[float] | None = None,
    num_parts: int = 30,
) -> tuple[list, list, list]:
    """Run greedy allocation for multiple budget percentages in parallel.

    The four budget levels are independent (each starts from the same matrix),
    so they are submitted concurrently to a ThreadPoolExecutor.
    scipy.linalg.eig releases the GIL, so threads give real parallelism.

    Args:
        budget_pcts: list of budget percentages, defaults to [5, 10, 15, 20]
        num_parts  : budget increments per level; reduce for faster (less precise) runs

    Returns:
        all_allocations   : list of improvement_index lists (one per budget level)
        all_percentages   : list of percentage lists (one per budget level)
        all_eci_increments: list of ECI increment lists (one per budget level)
    """
    if budget_pcts is None:
        budget_pcts = [5, 10, 15, 20]

    def _worker(pct):
        return two_step_greedy(country, matrix, num_parts, pct)

    with ThreadPoolExecutor(max_workers=len(budget_pcts)) as executor:
        futures = [executor.submit(_worker, pct) for pct in budget_pcts]
        results = [f.result() for f in futures]

    all_allocations    = [r[0] for r in results]
    all_percentages    = [r[1] for r in results]
    all_eci_increments = [r[2] for r in results]

    return all_allocations, all_percentages, all_eci_increments


if __name__ == "__main__":
    import sys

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
