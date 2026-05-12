"""
metrics/complexity.py — MCP, MCC, MPP, ECI, PCI.

All functions accept and return plain numpy arrays or Python lists to stay
compatible with downstream code that was written before this refactor.

Performance note: the original notebook used nested Python loops O(n³ or n⁴).
Every function here is fully vectorised with numpy, giving ~100–1000× speedup
on typical dataset sizes (~200 countries × 18 categories).
"""

import operator

import numpy as np
from scipy import linalg as LA


# ---------------------------------------------------------------------------
# MCP — Market Comparative Position (Revealed Comparative Advantage matrix)
# ---------------------------------------------------------------------------

def compute_mcp(matrix: list) -> tuple:
    """Compute the binary RCA matrix from an export data matrix.

    MCP[c, p] = 1  if country c's share of product p exceeds the world average
                0  otherwise

    This is equivalent to RCA (Balassa index) > 1.

    Args:
        matrix: list-of-lists from df_to_matrix().
                matrix[0]   = header: ['Country', prod1, prod2, ...]
                matrix[1:]  = data:   [country_name, v1, v2, ...]

    Returns:
        country_list  : list of country names
        product_list  : list of product/category names
        mcp           : 2-D list (n_countries × n_products) of 0/1
        product_sum   : list of total world exports per product
        country_sum   : list of total exports per country
    """
    product_list = matrix[0][1:]
    country_list = [matrix[i][0] for i in range(1, len(matrix))]

    exports = np.array(
        [matrix[i][1:] for i in range(1, len(matrix))], dtype=float
    )

    country_sum_arr = exports.sum(axis=1)          # (n_countries,)
    product_sum_arr = exports.sum(axis=0)          # (n_products,)
    world_total = product_sum_arr.sum()

    with np.errstate(divide="ignore", invalid="ignore"):
        country_share = exports / country_sum_arr[:, None]   # each country's product share
        world_share   = product_sum_arr / world_total        # world product share

    mcp_arr = (country_share > world_share).astype(int)

    return (
        country_list,
        product_list,
        mcp_arr.tolist(),
        product_sum_arr.tolist(),
        country_sum_arr.tolist(),
    )


# ---------------------------------------------------------------------------
# MCC — Country-Country Similarity
# ---------------------------------------------------------------------------

def compute_mcc(mcp: list) -> list:
    """Compute the country–country similarity matrix from MCP.

    MCC[c, c'] = Σ_p  MCP[c,p] · MCP[c',p] / (diversity[c] · ubiquity[p])

    where diversity[c] = Σ_p MCP[c,p]  and  ubiquity[p] = Σ_c MCP[c,p].

    Returns: 2-D list (n_countries × n_countries)
    """
    m = np.array(mcp, dtype=float)
    kc = m.sum(axis=1)          # diversity
    kp = m.sum(axis=0)          # ubiquity

    with np.errstate(divide="ignore", invalid="ignore"):
        # normalised[c, p] = MCP[c, p] / (kc[c] * kp[p])
        normalised = m / (kc[:, None] * kp[None, :])
    normalised = np.where(np.isfinite(normalised), normalised, 0.0)

    mcc = m @ normalised.T
    return mcc.tolist()


# ---------------------------------------------------------------------------
# MPP — Product-Product Similarity
# ---------------------------------------------------------------------------

def compute_mpp(mcp: list) -> list:
    """Compute the product–product similarity matrix from MCP.

    MPP[p, p'] = Σ_c  MCP[c,p] · MCP[c,p'] / (ubiquity[p] · diversity[c])

    Returns: 2-D list (n_products × n_products)
    """
    m = np.array(mcp, dtype=float)
    kc = m.sum(axis=1)   # diversity (n_countries,)
    kp = m.sum(axis=0)   # ubiquity  (n_products,)

    with np.errstate(divide="ignore", invalid="ignore"):
        normalised = m / (kp[None, :] * kc[:, None])
    normalised = np.where(np.isfinite(normalised), normalised, 0.0)

    mpp = m.T @ normalised
    return mpp.tolist()


# ---------------------------------------------------------------------------
# ECI — Economic Complexity Index
# ---------------------------------------------------------------------------

def compute_eci(mcc: list) -> list:
    """Compute ECI from the MCC matrix.

    Uses the second eigenvector of MCC, normalised to zero mean / unit variance.
    The sign is flipped so that higher ECI = more complex economy.

    Returns: list of ECI scores (one per country, same order as mcc rows)
    """
    arr = np.array(mcc, dtype=float)
    _, e_vecs = LA.eig(arr)

    vector = e_vecs[:, 1].real          # second eigenvector
    mean, std = vector.mean(), vector.std()

    if std == 0:
        return [0.0] * len(vector)

    if vector[0] < 0:
        return ((vector - mean) / std).tolist()
    else:
        return ((-vector + mean) / std).tolist()


# ---------------------------------------------------------------------------
# PCI — Product Complexity Index
# ---------------------------------------------------------------------------

def compute_pci(mpp: list) -> list:
    """Compute PCI from the MPP matrix.

    Uses the second eigenvector of MPP, normalised to zero mean / unit variance.
    Sign convention mirrors the original notebook (checks second-to-last element).

    Returns: list of PCI scores (one per product, same order as mpp rows)
    """
    arr = np.array(mpp, dtype=float)
    _, e_vecs = LA.eig(arr)

    vector = e_vecs[:, 1].real
    mean, std = vector.mean(), vector.std()

    if std == 0:
        return [0.0] * len(vector)

    # Sign convention: check second-to-last element (from original notebook)
    if vector[-2] > 0:
        return ((vector - mean) / std).tolist()
    else:
        return ((-vector + mean) / std).tolist()


# ---------------------------------------------------------------------------
# Convenience: full ECI pipeline from a matrix
# ---------------------------------------------------------------------------

def get_eci_dict(matrix: list) -> list[tuple]:
    """Run the full pipeline (MCP → MCC → ECI) and return a sorted list of
    (country_name, eci_value) tuples, ascending by ECI.
    """
    country_list, _, mcp, _, _ = compute_mcp(matrix)
    mcc = compute_mcc(mcp)
    eci = compute_eci(mcc)
    eci_dict = dict(zip(country_list, eci))
    return sorted(eci_dict.items(), key=operator.itemgetter(1))


def build_eci_timeseries(matrices_by_year: dict[int, list]) -> dict[str, list[tuple]]:
    """Build a {country: [(year, eci), ...]} dict across multiple years.

    Args:
        matrices_by_year: {year: matrix} from utils.io.load_clean_csvs()

    Returns:
        {country_name: [(year, eci_value), ...]}  sorted by year
    """
    from collections import defaultdict
    result: dict[str, list] = defaultdict(list)
    for year in sorted(matrices_by_year):
        for country, eci_val in get_eci_dict(matrices_by_year[year]):
            result[country].append((year, eci_val))
    return dict(result)
