"""
viz/gdp.py — GDP visualisations.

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
        x = [int(t[0]) for t in gdp_range_dict[country]]
        y = [float(t[1]) / 1e9 for t in gdp_range_dict[country]]
        ax.plot(x, y, label=country)

    ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.tick_params(axis='x', rotation=45)
    ax.set_ylabel('GDP in USD (billions)')
    plt.legend()
    plt.title('GDP Comparison Among Peer Countries')

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path)

    return fig
