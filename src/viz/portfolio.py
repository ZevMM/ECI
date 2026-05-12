"""
viz/portfolio.py — Budget allocation visualisations (greedy output).

STATUS: IMPLEMENTED.
See REFACTOR_PLAN.md §4.3 for full implementation notes.

Source notebook cells: 124/141 (pie_plot), 143 (eic_growth_plot),
                       139 (cal_allocation), 148 (write_tableu)
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import dataframe_image as dfi


def cal_allocation(
    allocations: list,
    percentages: list,
    indices: list,
    num_to_products: dict,
) -> list[dict]:
    """Convert raw greedy output to human-readable allocation dicts.

    Args:
        allocations    : raw allocation data (ignored here, uses indices)
        percentages    : list of percentage lists (one per budget level)
        indices        : list of index lists (one per budget level)
        num_to_products: {index: product_name} mapping

    Returns: list of {product_name: step_count} dicts, one per budget level

    Source: cell 139.
    """
    all_allocation_dict = []
    # Use indices if available, otherwise fallback to allocations (which might be the same thing)
    target_indices = indices if indices is not None else allocations
    
    for i in range(len(target_indices)):
        step_counts = {}
        for idx in target_indices[i]:
            product_name = num_to_products[idx]
            step_counts[product_name] = step_counts.get(product_name, 0) + 1
        all_allocation_dict.append(step_counts)
        
    return all_allocation_dict


def pie_plot(
    country: str,
    allocations: list[dict],
    budget_labels: list[str] | None = None,
    output_path: str | Path | None = None,
) -> go.Figure:
    """Donut pie chart showing budget allocation at each budget level.

    Args:
        country      : name of the country
        allocations  : list of {product: value} dicts (one per budget level)
        budget_labels: e.g. ["5%", "10%", "15%", "20%"]; defaults to these four
        output_path  : if given, save as PNG via kaleido

    Returns: plotly Figure object

    Implementation notes
    --------------------
    Source: cell 141.
    Use plotly.graph_objects with make_subplots(rows=1, cols=4, specs=...).
    Add Pie traces with hole=0.4.
    Filter out zero-value products before plotting.
    Font: Times New Roman.
    Title: '{country} ECI Growth Optimization Result'.
    Annotations show budget % in centre of each donut.
    """
    if budget_labels is None:
        budget_labels = ["5%", "10%", "15%", "20%"]
        
    num_plots = len(allocations)
    specs = [[{"type": "domain"}] * num_plots]
    fig = make_subplots(rows=1, cols=num_plots, specs=specs)
    
    # Standard donut annotations (center coordinates for 4 plots)
    # If num_plots != 4, we might need a more dynamic way, but requirements say cols=4.
    x_coords = [0.095, 0.37, 0.63, 0.91] if num_plots == 4 else np.linspace(0.1, 0.9, num_plots)
    annotations = []

    for i in range(num_plots):
        # Filter zero-value products
        filtered_alloc = {k: v for k, v in allocations[i].items() if v > 0}
        labels = list(filtered_alloc.keys())
        values = list(filtered_alloc.values())
        
        fig.add_trace(
            go.Pie(
                labels=labels,
                values=values,
                name=budget_labels[i],
                hole=0.4,
                hoverinfo="label+percent+name",
                textinfo="percent" if len(labels) < 10 else "none" # Hide text if too many slices
            ),
            row=1, col=i+1
        )
        
        # Add center annotation for budget %
        label_text = budget_labels[i].replace("%", "")
        annotations.append(
            dict(
                text=label_text,
                x=x_coords[i],
                y=0.5,
                font_size=20,
                showarrow=False,
                xref="paper",
                yref="paper"
            )
        )

    fig.update_layout(
        title_text=f"{country} ECI Growth Optimization Result",
        font=dict(family="Times New Roman"),
        annotations=annotations,
        width=1000,
        height=500
    )
    
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.write_image(str(output_path), engine="kaleido")
        
    return fig


def eci_growth_plot(
    country: str,
    percentages: list,
    eci_increments: list,
    output_path: str | Path | None = None,
    budget_labels: list[str] | None = None,
) -> go.Figure:
    """Line plot of ECI over budget spending % for each budget level.

    Args:
        country       : name of the country
        percentages   : list of x-value lists (cumulative budget %)
        eci_increments: list of y-value lists (ECI at each step)
        output_path   : if given, save as PNG via kaleido
        budget_labels : e.g. ["5%", "10%", "15%", "20%"]

    Returns: plotly Figure object

    Source: cell 143.
    Use plotly.graph_objects.Scatter.
    Title: '{country} ECI Increment'.
    Legend: reversed trace order.
    Font: Times New Roman.
    """
    if budget_labels is None:
        budget_labels = ["5%", "10%", "15%", "20%"]
        
    fig = go.Figure()
    
    for i in range(len(percentages)):
        fig.add_trace(
            go.Scatter(
                x=percentages[i],
                y=eci_increments[i],
                name=budget_labels[i],
                mode="lines+markers",
                line=dict(width=2),
                marker=dict(size=6)
            )
        )
        
    fig.update_layout(
        title=f"{country} ECI Increment",
        xaxis_title="Budget Spent (%)",
        yaxis_title="ECI",
        font=dict(family="Times New Roman"),
        legend=dict(traceorder="reversed"),
        width=930,
        height=450
    )
    
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.write_image(str(output_path), engine="kaleido")
        
    return fig


def write_portfolio_table(
    country: str,
    year: int,
    all_allocations: list[dict],
    all_eci_increments: list,
    budgets: list[str],
    product_list: list[str],
    output_path: str | Path | None = None,
) -> None:
    """Export a summary table of allocations and ECI increments.

    Args:
        country           : name of the country
        year              : target year
        all_allocations   : list of {product: step_count} dicts
        all_eci_increments: list of ECI increment lists
        budgets           : list of budget labels (e.g. ["5%", "10%"])
        product_list      : full list of products in the matrix
        output_path       : base path for output (e.g. results/table.xlsx)

    Source: cell 148 (write_tableu).
    Use openpyxl (not xlwt).
    Also export a PNG of the styled table via dataframe_image.
    """
    # 1. Identify products that were actually allocated something in ANY budget level
    active_products = []
    seen_products = set()
    for alloc in all_allocations:
        for product in product_list:
            if alloc.get(product, 0) > 0 and product not in seen_products:
                active_products.append(product)
                seen_products.add(product)
                
    # 2. Build the DataFrame
    # Rows: [Products] + [Final ECI]
    rows = []
    for p in active_products:
        row = [p]
        for i in range(len(all_allocations)):
            row.append(all_allocations[i].get(p, 0))
        rows.append(row)
        
    # Final ECI row
    row_footer = ["Increased ECI"]
    for i in range(len(all_eci_increments)):
        row_footer.append(f"{all_eci_increments[i][-1]:.4f}")
    
    # Combine into a DF
    df = pd.DataFrame(rows, columns=["labels"] + budgets)
    
    # Add footer row
    footer_df = pd.DataFrame([row_footer], columns=["labels"] + budgets)
    df = pd.concat([df, footer_df], ignore_index=True)
    
    # 3. Styling for PNG export
    def style_table(styler):
        # Alternate row colors
        styler = styler.apply(
            lambda x: [
                "background-color: #bdd6ef" if i % 2 == 1 else "background-color: #dfe9f9"
                for i in range(len(x))
            ],
            axis=0
        )
        # Highlight footer
        styler = styler.apply(
            lambda x: [
                "background-color: #2f5597; color: white; font-weight: bold" if i == len(x)-1 else ""
                for i in range(len(x))
            ],
            axis=0
        )
        # Style index/labels column
        styler = styler.set_properties(
            subset=["labels"],
            **{"text-align": "left", "font-weight": "bold"}
        )
        # Hide index
        styler = styler.hide(axis="index")
        return styler

    styled_df = df.style.pipe(style_table)
    
    # 4. Export
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Excel export (using openpyxl)
        excel_path = output_path.with_suffix(".xlsx")
        df.to_excel(excel_path, index=False, engine="openpyxl")
        
        # PNG export
        png_path = output_path.with_suffix(".png")
        dfi.export(styled_df, str(png_path), table_conversion="matplotlib")
        
    if output_path:
        print(f"Portfolio table for {country} {year} exported to {output_path}")


if __name__ == "__main__":
    import sys
    import os

    # Smoke test
    # Add src/ to path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    
    from analysis.greedy import run_greedy_all_budgets
    from utils.io import df_to_matrix
    
    print("Running smoke test for viz/portfolio.py ...")
    
    # Load sample data
    data_path = Path(__file__).resolve().parent.parent.parent / "data" / "clean" / "2023_clean.csv"
    if not data_path.exists():
        print(f"Skipping smoke test: {data_path} not found.")
        sys.exit(0)
        
    df = pd.read_csv(data_path)
    matrix = df_to_matrix(df)
    product_list = matrix[0][1:]
    num_to_products = {i: name for i, name in enumerate(product_list)}
    
    country = "Vietnam"
    print(f"Running greedy for {country} (num_parts=10 for speed) ...")
    all_alloc, all_pct, all_eci = run_greedy_all_budgets(country, matrix, num_parts=10)
    
    # 1. cal_allocation
    print("Testing cal_allocation ...")
    alloc_dicts = cal_allocation(all_alloc, all_pct, all_alloc, num_to_products)
    print(f"Allocated to {len(alloc_dicts[0])} products in 5% budget.")
    
    # 2. pie_plot
    print("Testing pie_plot ...")
    pie_fig = pie_plot(country, alloc_dicts, output_path="test_pie.png")
    print("Pie plot generated.")
    
    # 3. eic_growth_plot
    print("Testing eci_growth_plot ...")
    growth_fig = eci_growth_plot(country, all_pct, all_eci, output_path="test_growth.png")
    print("Growth plot generated.")
    
    # 4. write_portfolio_table
    print("Testing write_portfolio_table ...")
    write_portfolio_table(
        country, 2023, alloc_dicts, all_eci, ["5%", "10%", "15%", "20%"], 
        product_list, output_path=Path("test_table")
    )
    print("Portfolio table generated.")
    
    print("Smoke test complete.")
