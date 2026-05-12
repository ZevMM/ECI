"""
metrics/opportunity.py — Opportunity Gain and Marginal Opportunity Gain.

These measure how much a country would benefit (in ECI terms) from entering
a product it does not currently export competitively.
"""

import numpy as np


def compute_opportunity_gain(
    mcp: list,
    proximity: list,
    pci: list,
    distance: list,
) -> np.ndarray:
    """Compute the opportunity gain matrix.

    OG[c, p] = Σ_k (Proximity[p,k] / Σ_l Proximity[l,k]) · (1 - MCP[c,k]) · PCI[k]
               - (1 - Distance[c,p]) · PCI[p]
             = 0  if MCP[c, p] == 1   (country already exports product p)

    Intuitively: the gain in ECI-weighted product complexity that country c
    would obtain by entering product p, discounted by how close the country
    already is to p's neighbourhood.

    Args:
        mcp       : 2-D list (n_countries × n_products)
        proximity : 2-D list (n_products × n_products)
        pci       : 1-D list of PCI scores (n_products,)
        distance  : 2-D list (n_countries × n_products) from compute_distance()

    Returns: numpy array (n_countries × n_products)
    """
    m    = np.array(mcp,       dtype=float)
    prox = np.array(proximity, dtype=float)
    p    = np.array(pci,       dtype=float)
    d    = np.array(distance,  dtype=float)

    # Column-normalise proximity: prox_norm[p, k] = prox[p, k] / Σ_l prox[l, k]
    col_sum = prox.sum(axis=0)                              # (n_products,)
    with np.errstate(divide="ignore", invalid="ignore"):
        prox_norm = prox / col_sum[None, :]                 # (n_products, n_products)
    prox_norm = np.where(np.isfinite(prox_norm), prox_norm, 0.0)

    # term1[c, p] = Σ_k prox_norm[p,k] · (1 - m[c,k]) · pci[k]
    #             = (prox_norm @ pci)[p] - (m * pci) @ prox_norm.T [c,p]
    prox_norm_pci = prox_norm @ p                          # (n_products,)
    m_pci         = m * p[None, :]                         # (n_countries, n_products)
    term1 = prox_norm_pci[None, :] - m_pci @ prox_norm.T  # (n_countries, n_products)

    # term2[c, p] = (1 - distance[c,p]) · pci[p]
    term2 = (1.0 - d) * p[None, :]                        # (n_countries, n_products)

    og = term1 - term2
    og = np.where(m == 1, 0.0, og)                        # zero out already-exported products
    return og


def compute_marginal_opportunity_gain(
    mcp: list,
    opportunity_gain: np.ndarray,
    country_sum: list,
    product_sum: list,
    matrix: list,
) -> np.ndarray:
    """Compute the marginal opportunity gain matrix.

    MOG[c, p] = OG[c, p] · export[c,p] / (expected_export[c,p] - export[c,p])
              = 0  if MCP[c, p] == 1

    where expected_export[c,p] = product_sum[p] · country_sum[c] / world_total

    Args:
        mcp             : 2-D list (n_countries × n_products)
        opportunity_gain: numpy array from compute_opportunity_gain()
        country_sum     : list of total exports per country (from compute_mcp)
        product_sum     : list of total world exports per product (from compute_mcp)
        matrix          : the original data matrix (to get raw export values)

    Returns: numpy array (n_countries × n_products)
    """
    m     = np.array(mcp,          dtype=float)
    cs    = np.array(country_sum,  dtype=float)
    ps    = np.array(product_sum,  dtype=float)
    og    = np.array(opportunity_gain, dtype=float)

    exports = np.array(
        [matrix[i][1:] for i in range(1, len(matrix))], dtype=float
    )

    world_total = ps.sum()
    expected    = np.outer(cs, ps) / world_total           # (n_countries, n_products)

    with np.errstate(divide="ignore", invalid="ignore"):
        marginal = og * exports / (expected - exports)
    marginal = np.where(np.isfinite(marginal), marginal, 0.0)
    marginal = np.where(m == 1, 0.0, marginal)

    return marginal
