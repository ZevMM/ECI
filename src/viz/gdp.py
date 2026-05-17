"""
viz/gdp.py — GDP visualisations and growth tags.

Source notebook cells: 35 (gdp_comparison_graph), 32 (aagrate)
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


def aagrate(values: list[float]) -> float:
    """Compute the Average Annual Growth Rate across a sequence of values.

    AAGR = (1/n) · Σ_{i=0}^{n-1} ((v[i+1] - v[i]) / v[i]) × 100

    Note: divides by len(values), not len(values)-1 — matches notebook cell 32
    behaviour (mislabelled as CAGR in original; kept as-is intentionally).
    """
    tot = 0
    for i in range(len(values) - 1):
        tot += ((values[i + 1] - values[i]) / values[i]) * 100
    return tot / len(values)


def gdp_growth_tags(
    country: str,
    gdp_range_dict: dict,
    peer_countries: list[str],
    category: str = "emerging",
) -> dict:
    """Compute GDP growth rate labels for jsonout.

    Args:
        country        : main country name
        gdp_range_dict : {country: [(year_str, value), ...]} from load_gdp()
        peer_countries : list of comparable countries (used for relative comparison)
        category       : "developed" or "emerging" — sets growth rate thresholds

    Returns dict with keys:
        [GDP growth rate]          : AAGR as a percentage string, e.g. "3.4%"
        [GDP growth quality]       : "high" | "medium" | "low" | "negative"
        [Relative GDP growth quality]: "above peers" | "with peers" | "below peers"
    """
    thresholds = {
        "developed": (2.0, 4.0),
        "emerging":  (4.0, 7.0),
    }
    lo, hi = thresholds.get(category, thresholds["emerging"])

    def _aagr(name: str) -> float | None:
        if name not in gdp_range_dict or not gdp_range_dict[name]:
            return None
        vals = [float(v) for _, v in gdp_range_dict[name] if v is not None]
        if len(vals) < 2:
            return None
        return aagrate(vals)

    main_rate = _aagr(country)
    if main_rate is None:
        return {
            "[GDP growth rate]": "N/A",
            "[GDP growth quality]": "unknown",
            "[Relative GDP growth quality]": "unknown",
        }

    if main_rate < 0:
        quality = "negative"
    elif main_rate < lo:
        quality = "low"
    elif main_rate < hi:
        quality = "medium"
    else:
        quality = "high"

    peer_rates = [r for c in peer_countries if c != country and (r := _aagr(c)) is not None]
    if peer_rates:
        peer_avg = sum(peer_rates) / len(peer_rates)
        if main_rate > peer_avg * 1.1:
            relative = "above"
        elif main_rate < peer_avg * 0.9:
            relative = "below"
        else:
            relative = "in the middle of"
    else:
        relative = "unknown"

    return {
        "[GDP growth rate]":          f"{main_rate:.1f}%",
        "[GDP growth quality]":       quality,
        "[Relative GDP growth quality]": relative,
    }


def gdp_comparison_graph(
    country_names: list[str],
    gdp_range_dict: dict,
    output_path: str | Path | None = None,
) -> plt.Figure:
    """Plot GDP over time for a list of peer countries.

    Args:
        country_names  : list of canonical country names to plot
        gdp_range_dict : {country: [(year_str, value), ...]} from utils.io.load_gdp()
        output_path    : if given, save figure as PNG

    Returns: matplotlib Figure
    """
    fig, ax = plt.subplots()

    for country in country_names:
        if country not in gdp_range_dict:
            print(f"Warning: {country} not found in GDP data, skipping.")
            continue
        x = [int(t[0]) for t in gdp_range_dict[country]]
        y = [float(t[1]) / 1e9 for t in gdp_range_dict[country]]
        ax.plot(x, y, label=country)

    ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.tick_params(axis='x', rotation=45)
    ax.set_ylabel('GDP in USD (billions)')
    plt.legend()

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path)

    return fig
