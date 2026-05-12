# ECI Codebase Refactor Plan

## What this document is for

This document is the handoff guide for anyone (human or agent) continuing the
refactor of the ECI analysis codebase.  It describes the source material,
the target module structure, and exactly what remains to be implemented.

**Source of truth:** `Spring2026.ipynb` (168 cells).  All function references below
include cell numbers so you can cross-check.

---

## 1. Module structure

```
ECI/
  ECI_Pipeline.ipynb     ← main notebook (user-facing entry point)
  requirements.txt       ← pinned dependencies
  REFACTOR_PLAN.md       ← this file
  Country_Code.csv
  Spring2026.ipynb       ← source notebook (do not delete)

  src/
    config.py            ✅ done  — paths, year list, CATEGORY_MAP, REPORT_IMAGES
    pipeline.py          ✅ done  — CLI entry point

    data/
      retrieve.py        ✅ done  — Comtrade API fetch + merge
      clean.py           ✅ done  — category aggregation

    utils/
      io.py              ✅ done  — df_to_matrix, load_gdp, read_csv_matrix, rank
      names.py           ✅ done  — country name normalisation / aliases

    metrics/
      complexity.py      ✅ done  — compute_mcp, mcc, mpp, eci, pci; get_eci_dict;
                                    build_eci_timeseries (VECTORISED)
      proximity.py       ✅ done  — compute_proximity, compute_distance (VECTORISED)
      opportunity.py     ✅ done  — compute_opportunity_gain,
                                    compute_marginal_opportunity_gain (VECTORISED)

    analysis/
      rid.py             ✅ done  — compute_rid, export_rid_table
      soi.py             ✅ done  — compute_soi_adi, _oppgain, _exp; soi_percentile_label
      greedy.py          ✅ done  — two_step_greedy, run_greedy_all_budgets
      sensitivity.py     ✅ done  — shock_coefficient, sensitivity_graphs,
                                    compute_eci_for_country, get_top_sensitive_industries
      sdv_sids.py        ✅ done  — sdv_and_sids

    viz/
      gdp.py             ✅ done  — aagrate, gdp_comparison_graph
      eci_viz.py         ✅ done  — eci_comparison_graph, gdp_and_eci_graph,
                                    export_eci_change_text
      portfolio.py       ✅ done  — cal_allocation, pie_plot, eci_growth_plot,
                                    write_portfolio_table
```

---

## 2. Dependency graph

```
Spring2026.ipynb
│
├─ utils/io.py           (no internal deps)
├─ utils/names.py        (no internal deps)
│
├─ metrics/complexity.py (depends on: utils/io)
├─ metrics/proximity.py  (depends on: numpy only)
├─ metrics/opportunity.py(depends on: numpy only)
│
├─ analysis/rid.py       (depends on: metrics/complexity, metrics/proximity)
├─ analysis/soi.py       (depends on: analysis/rid, metrics/opportunity)
├─ analysis/greedy.py    (depends on: metrics/complexity, metrics/proximity,
│                                     metrics/opportunity)
├─ analysis/sensitivity.py (depends on: metrics/complexity)
├─ analysis/sdv_sids.py  (depends on: metrics/complexity, metrics/proximity,
│                                     metrics/opportunity)
│
├─ viz/gdp.py            (depends on: utils/io)
├─ viz/eci_viz.py        (depends on: metrics/complexity, viz/gdp)
└─ viz/portfolio.py      (depends on: analysis/greedy)
```

Remaining stubs: `analysis/sdv_sids.py`, `viz/portfolio.py`.

---

## 3. Analysis stubs — implementation notes

### 3.1  `analysis/rid.py` — compute_rid, export_rid_table

**Source cells:** 53, 54, 55, 57, 59, 61

**`compute_rid(df_current, country_list, distance_current)`**

```python
# Steps:
matrix2 = df_to_matrix(df_current)          # utils.io
_, _, mcp2, ps2, _ = compute_mcp(matrix2)   # metrics.complexity
prox2 = compute_proximity(mcp2, ps2)        # metrics.proximity
dist2 = compute_distance(mcp2, prox2)       # metrics.proximity

# Build country_list2 and product_list2 from matrix2
country_list2 = [matrix2[i][0] for i in range(1, len(matrix2))]
product_list2 = matrix2[0][1:]

# RID = distance_future - distance_current  (only for countries in both lists)
rid = {}
for i, c in enumerate(country_list):
    if c in country_list2:
        j = country_list2.index(c)
        rid[c] = np.array(dist2[j]) - np.array(distance_current[i])
return rid, country_list2, product_list2
```

**`export_rid_table(rid, product_list, countries, sort_by, output_path)`**

Build a DataFrame: rows = products, columns = ['Category'] + [c+' RID' for c in countries].
Sort by `sort_by` country's RID column (ascending).
Export to .xlsx with `df.to_excel(output_path, index=True)`.
Also export a styled PNG using `dataframe_image.export(styled_df, png_path, table_conversion='matplotlib')`.
For styling see cell 57: alternate row grey, grey column headers, Times New Roman font.

**Known issues:**
- The notebook called the comparison DataFrame `df2` (2020 data) as `df_middle`, but a comment says it was
  changed from `df_middle` to `df2`.  Clarify with the team which year the "comparison" year should be.
- `compute_adi` in the notebook is what we call `compute_rid` here (ADI = Absolute Distance Index).

---

### 3.2  `analysis/soi.py` — SOI variants

**Source cells:** 76, 77, 78, 84, 85–86, 91

**Core pattern (same for all three variants):**

```python
import statsmodels.formula.api as smf

for i, c in enumerate(country_list):
    if c not in country_list2:
        continue
    j = country_list2.index(c)
    independent = [...]   # n_products floats
    dependent   = [...]   # n_products floats
    dfs = pd.DataFrame({'I': independent, 'D': dependent})
    model = smf.ols('D ~ I', data=dfs).fit()
    soi[c] = model.rsquared_adj
```

**Variants:**
- `compute_soi_adi`:    independent = opportunity_gain[i],  dependent = rid[c]
- `compute_soi_oppgain`: independent = opportunity_gain[i], dependent = opportunity_gain2[j]
- `compute_soi_exp`:    independent = opportunity_gain[i],  dependent = exp_change.loc[c,:]

**`soi_percentile_label(soi_value, sorted_soi)`** (cell 86):
```python
rank = [s[1] for s in sorted_soi].index(soi_value) + 1
pctile = rank / len(sorted_soi)
if pctile < 0.25: return "low"
if pctile > 0.75: return "high"
return "medium"
```

**Known issues:**
- `compute_soi_adi` in cell 76 has a hardcoded output path using a counter variable `zzz` in the
  filename — remove this; use the `output_path` parameter.
- Cell 80 notes: "common2, independent, and dependent are all empty" — this is a known bug.
  The issue is that `compute_soi_adi` is called with `country_list` as both the first and fourth
  argument (cell 84), so the inner loop will always find matches but `common2` is never populated.
  Verify the intended behaviour with the team.

---

### 3.3  `analysis/greedy.py` — two_step_greedy

**Source cells:** 121, 127–130

This is the most complex function (~150 lines in the notebook).  Key steps:

1. Load matrix for the given year (or accept as argument — prefer accepting as argument).
2. Find `country_index` for the country (handle USA/France substring matching — but after
   upstream name normalisation this may be a simple equality check).
3. `budget = (budget_pct/100) * total_export`; `share = budget / num_parts`.
4. Get `weapon_index` and store `weapon_value` — weapons are never changed.
5. Compute full metrics: `mcp, mcc, eci, mpp, pci, distance` on the original matrix.
6. Loop until `total + 200 >= budget`:
   - At each step, try two paths with `copy.deepcopy(improved_matrix)`:
     - Path 1: find product `j` with highest `opportunity_gain[country_index-1][j]`
               where `mcp[country_index-1][j] == 0`; add `share` to `matrix[country_index][j+1]`
     - Path 2: find product `j` with highest `marginal_opportunity_gain[country_index-1][j]`
   - For each path, re-run MCP+MCC+ECI on the modified matrix
   - Choose the path with higher ECI; update `improved_matrix`
   - Record the chosen index, cumulative % spent, and ECI value

**Known issues:**
- The notebook runs this 4 separate times (cells 127–130) with hardcoded year/budget values.
  `run_greedy_all_budgets` wraps this cleanly.
- `multiplier` variable in the original code is poorly named and tracks step count, not a
  multiplier per se — rename to `step` for clarity.
- Weapons excluded via index — this should use the product name, not a hardcoded column index.

---

### 3.4  `analysis/sensitivity.py`

**Source cells:** 155–163

**`compute_eci_for_country(matrix, country_name)`** (cell 158, function `eci()`):
```python
country_list, _, mcp, _, _ = compute_mcp(matrix)
mcc = compute_mcc(mcp)
eci = compute_eci(mcc)
idx = country_list.index(country_name)
return eci[idx]
```

**`shock_coefficient(matrix, country_name, industry_name, shock_multipliers)`** (cell 159):
```python
country = [matrix[i][0] for i in range(1, len(matrix))]
ind = country.index(country_name)
industry = matrix[0]
indc = industry.index(industry_name)
results = []
for m in shock_multipliers:
    raw = copy.deepcopy(matrix)
    raw[ind + 1][indc] *= (1 + m)
    results.append(compute_eci_for_country(raw, country_name))
return shock_multipliers, np.array(results)
```

**Known issues:**
- Original uses `ind = country.index(...)` where `country` is `list(zip(*matrix))[0]` — this
  includes the header row.  Use `range(1, len(matrix))` instead.
- The `eci()` function in cell 158 duplicates `compute_eci` from metrics/complexity — replace
  with a call to the canonical version.

---

### 3.5  `analysis/sdv_sids.py`

**Source cells:** 72–73

The `sdv_and_sids` function in cell 72 reimplements MCP, MPP, PCI, and proximity from scratch.
Replace those with calls to the canonical metrics functions.

The function reads a CSV by filename `f"{year}.csv"` — this should use the clean CSV path
from `config.py`.

Key outputs (written to a text file):
- Top-N products by opportunity gain relative to leading economies
- Top-N products by proximity distance from SIDS basket

---

## 4. Viz stubs — implementation notes

All viz functions should:
- Accept `output_path` instead of hardcoding Google Drive paths
- Use `output_path.parent.mkdir(parents=True, exist_ok=True)` before saving
- NOT call `plt.show()` — return the figure and let the notebook/caller decide

### 4.1  `viz/gdp.py`

**`aagrate(values)`** (cell 32):  simple loop, no external deps.

**`gdp_comparison_graph(...)`** (cell 35):
- fig, ax = plt.subplots()
- For each country: plot (years, gdp_billions) with label=country_name
- ax.xaxis.set_major_locator(MultipleLocator(1)); ax.tick_params(axis='x', rotation=45)

### 4.2  `viz/eci_viz.py`

**`eci_comparison_graph(...)`** (cell 40):
- Identical structure to gdp_comparison_graph but y = ECI values
- Return (fig, tags) where tags has "[ECI growth quality]"

**`gdp_and_eci_graph(...)`** (cell 45):
- Dual-axis: ax1 (GDP, red), ax2=ax1.twinx() (ECI, blue)
- Only plot years present in both datasets for the country

### 4.3  `viz/portfolio.py`

**`cal_allocation(...)`** (cell 139):
- See the source cell — converts greedy indices + percentages to product name → amount dicts
- Returns a list of 4 dicts (one per budget level)

**`pie_plot(...)`** (cell 141 — use this version, not cell 124):
- 4-subplot donut chart via plotly
- Filter zero-value products before passing labels/values

**`eci_growth_plot(...)`** (cell 143):
- Scatter traces with different budget levels
- write_image with kaleido engine

**`write_portfolio_table(...)`** (cell 148, function `write_tableu`):
- Use openpyxl instead of xlwt
- Export styled PNG via dataframe_image

---

## 5. Known cross-cutting issues

| Issue | Location | Fix |
|-------|----------|-----|
| `xlwt` removed in Python 3.9+ | analysis/greedy, viz/portfolio | Use `openpyxl` |
| Hardcoded Google Drive paths | everywhere | Use `config.py` + `output_path` args |
| Country name mismatches | everywhere | Handled upstream by `utils/names.normalise_country_names()` |
| `np.float` deprecation | datacleaning2022.ipynb | Already fixed in clean.py |
| Kaleido/Plotly version pin | requirements.txt | `plotly==5.3.1`, `kaleido==0.2.1` |
| `pie_plot` duplicated (cells 124, 141) | viz/portfolio | Use cell 141 (updated version) |
| `compute_mcp` duplicated (cells 17, 103) | metrics/complexity | Unified, use canonical version |
| `read_country` duplicated (cells 72, 157) | utils/io | Unified as `read_csv_matrix()` |
| `zzz` counter in SOI output path | analysis/soi | Remove; use `output_path` param |

---

## 6. Environment setup

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Register as Jupyter kernel
pip install ipykernel
python -m ipykernel install --user --name eci-venv --display-name "ECI (venv)"
```

After setup, select the "ECI (venv)" kernel in ECI_Pipeline.ipynb.

---

## 7. Testing

No test suite exists yet.  When implementing a stub module, add a minimal smoke test
at the bottom under `if __name__ == "__main__":` using the 2023 clean CSV data.

Example for `analysis/rid.py`:
```python
if __name__ == "__main__":
    import pandas as pd
    from utils.io import df_to_matrix, load_gdp
    from metrics.complexity import compute_mcp
    from metrics.proximity import compute_proximity, compute_distance

    df_main = pd.read_csv("data/clean/2023_clean.csv")
    df_comp = pd.read_csv("data/clean/2022_clean.csv")
    matrix = df_to_matrix(df_main)
    country_list, _, mcp, product_sum, _ = compute_mcp(matrix)
    proximity = compute_proximity(mcp, product_sum)
    distance  = compute_distance(mcp, proximity)
    rid, cl2, pl2 = compute_rid(df_comp, country_list, distance)
    print(f"RID computed for {len(rid)} countries, {len(pl2)} products")
```
