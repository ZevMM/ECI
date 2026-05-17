"""
viz/eci_viz.py — ECI visualisations (peer comparison, GDP+ECI dual-axis).

Source notebook cells: 40 (eci_comparison_graph), 45 (gdp_and_eci_graph),
                       42/43 (eci_change text export)
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


def eci_comparison_graph(
    country_names: list[str],
    eci_timeseries: dict,
    main_country: str,
    output_path: str | Path | None = None,
) -> tuple[plt.Figure, dict]:
    """Plot ECI over time for a list of peer countries.

    Args:
        country_names  : list of canonical country names to plot
        eci_timeseries : {country: [(year, eci), ...]} from metrics.complexity.build_eci_timeseries()
        main_country   : highlighted country; used to compute ECI quality label
        output_path    : if given, save figure as PNG

    Returns:
        fig  : matplotlib Figure
        tags : {"[ECI growth quality]": "increased" | "similar" | "decreased"}
    """
    fig, ax = plt.subplots()

    present = [c for c in country_names if c in eci_timeseries]
    for country in present:
        x = [int(t[0]) for t in eci_timeseries[country]]
        y = [t[1] for t in eci_timeseries[country]]
        ax.plot(x, y, label=country)

    missing = set(country_names) - set(present)
    if missing:
        print(f"Warning: countries not in ECI timeseries, skipping: {missing}")

    ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.tick_params(axis='x', rotation=45)
    ax.set_ylabel('ECI')
    plt.legend()

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path)

    main_final = eci_timeseries[main_country][-1][1]
    peer_avg = sum(eci_timeseries[c][-1][1] for c in present) / max(len(present), 1)

    if main_final > peer_avg * 1.05:
        standing = "above the peer average"
    elif main_final >= peer_avg * 0.95:
        standing = "comparable to the peer average"
    else:
        standing = "below the peer average"

    return fig, {"[ECI peer standing]": standing}


def gdp_and_eci_graph(
    country_name: str,
    gdp_range_dict: dict,
    eci_timeseries: dict,
    output_path: str | Path | None = None,
) -> plt.Figure:
    """Dual-axis plot: GDP (left y-axis, red) and ECI (right y-axis, blue) vs year.

    Only plots years present in both datasets for the country.

    Args:
        country_name   : canonical country name
        gdp_range_dict : from utils.io.load_gdp()
        eci_timeseries : from metrics.complexity.build_eci_timeseries()
        output_path    : if given, save figure as PNG

    Returns: matplotlib Figure
    """
    gdp_by_year = {int(t[0]): float(t[1]) / 1e9 for t in gdp_range_dict[country_name]}
    eci_by_year = {t[0]: t[1] for t in eci_timeseries[country_name]}

    shared_years = sorted(set(gdp_by_year) & set(eci_by_year))

    fig, ax1 = plt.subplots()

    ax1.set_ylabel('GDP in USD (billions)')
    ax1.xaxis.set_major_locator(MultipleLocator(1))
    ax1.tick_params(axis='x', rotation=45)
    ax1.plot(shared_years, [gdp_by_year[y] for y in shared_years], color='red', label='GDP')
    ax1.legend(loc='upper left')

    ax2 = ax1.twinx()
    ax2.set_ylabel('ECI')
    ax2.plot(shared_years, [eci_by_year[y] for y in shared_years], color='blue', label='ECI')
    ax2.legend(loc='upper right')


    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path)

    return fig


def export_eci_change_text(
    country_names: list[str],
    eci_timeseries: dict,
    output_path: str | Path,
) -> None:
    """Write a text file summarising the ECI change for each country.

    For each country, writes the year-by-year ECI values and the total change
    (last value minus first value).
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        for country in country_names:
            series = eci_timeseries[country]
            total_change = series[-1][1] - series[0][1]
            f.write(f"{country}\n")
            for year, eci_val in series:
                f.write(f"  {year}: {eci_val}\n")
            f.write(f"  total change: {total_change}\n\n")


if __name__ == "__main__":
    import sys
    from pathlib import Path as _Path

    sys.path.insert(0, str(_Path(__file__).parents[1]))

    from utils.io import load_clean_csvs
    from metrics.complexity import build_eci_timeseries

    clean_dir = _Path(__file__).parents[2] / "data" / "clean"
    matrices = load_clean_csvs(clean_dir, list(range(2019, 2024)))
    eci_ts = build_eci_timeseries(matrices)

    countries = ["Vietnam", "Singapore", "Malaysia", "Philippines"]
    fig, tags = eci_comparison_graph(countries, eci_ts, main_country="Vietnam")
    print("Tags:", tags)
    plt.show()
