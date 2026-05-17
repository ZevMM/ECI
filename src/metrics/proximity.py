"""
metrics/proximity.py — Proximity and Distance matrices.

Proximity[p, p'] measures how often countries export both products p and p'.
Distance[c, p] measures how far country c is from being competitive in product p.
"""

import numpy as np


def compute_proximity(mcp: list, product_sum: list = None) -> list:
    """Compute the product–product proximity matrix.

    Proximity[p, p'] = Σ_c MCP[c,p] · MCP[c,p'] / max(ubiquity[p], ubiquity[p'])

    where ubiquity[p] = Σ_c MCP[c,p]  (number of countries competitive in product p).

    Args:
        mcp         : 2-D list (n_countries × n_products) from compute_mcp()
        product_sum : unused — kept for API compatibility

    Returns: 2-D list (n_products × n_products)
    """
    m = np.array(mcp, dtype=float)
    kp = m.sum(axis=0)                          # ubiquity: # countries competitive per product

    co_occurrence = m.T @ m                     # (n_products, n_products)
    max_ubiquity = np.maximum(kp[:, None], kp[None, :])

    with np.errstate(divide="ignore", invalid="ignore"):
        proximity = co_occurrence / max_ubiquity
    proximity = np.where(np.isfinite(proximity), proximity, 0.0)

    return proximity.tolist()


def compute_distance(mcp: list, proximity: list) -> list:
    """Compute the country–product distance matrix.

    Distance[c, p] = 1 - Σ_{k≠p}(MCP[c,k] · Proximity[p,k]) / Σ_{k≠p}(Proximity[p,k])

    Intuitively: how far country c is from the productive neighbourhood of product p.
    Low distance = country already exports products closely related to p.

    Args:
        mcp       : 2-D list (n_countries × n_products)
        proximity : 2-D list (n_products × n_products) from compute_proximity()

    Returns: 2-D list (n_countries × n_products)
    """
    m = np.array(mcp, dtype=float)
    prox = np.array(proximity, dtype=float)

    # Proximity[p,p] = 1 by construction (a product is fully proximate to itself).
    # Exclude the diagonal to implement k ≠ p.
    prox_offdiag = prox.copy()
    np.fill_diagonal(prox_offdiag, 0.0)

    numerator   = m @ prox_offdiag             # (n_countries, n_products)
    denominator = prox_offdiag.sum(axis=1)     # (n_products,)

    with np.errstate(divide="ignore", invalid="ignore"):
        distance = 1.0 - numerator / denominator[None, :]
    distance = np.where(np.isfinite(distance), distance, 1.0)   # undefined → max distance

    return distance.tolist()
