"""
utils/names.py — canonical country name aliases used across the pipeline.

Comtrade, World Bank GDP data, and the UN all use slightly different names for
the same countries.  Every module that loads data should call
`normalise_country_names(df)` after reading so the rest of the pipeline sees
consistent names.
"""

# Maps any observed variant → canonical name used in this project.
# Add entries here if new mismatches are found.
COUNTRY_ALIASES: dict[str, str] = {
    "Plurinational State of Bolivia": "Bolivia",
    "Norway, Svalbard and Jan Mayen": "Norway",
    "Russian Federation":             "Russia",
    "Korea, Rep.":                    "South Korea",
    "Republic of Korea":              "South Korea",
    "Rep. of Korea":                  "South Korea",
    "France, Monaco":                 "France",
    "Congo, Dem. Rep.":               "Congo",
    "Congo, Rep.":                    "Congo",
    "Côte d'Ivoire":                  "Cote d'Ivoire",
    "C��te d'Ivoire":       "Cote d'Ivoire",   # encoding artefact
    "Bahamas, The":                   "Bahamas",
    "Yemen, Rep.":                    "Yemen",
    "Viet Nam":                       "Vietnam",
    "USA, Puerto Rico and US Virgin Islands": "USA",
    "United States":                  "USA",
}


def normalise_name(name: str) -> str:
    """Return the canonical name for a country, or the original if not in aliases."""
    return COUNTRY_ALIASES.get(name, name)


def normalise_country_names(df, column: str = "Country"):
    """Apply `normalise_name` to a DataFrame column in-place and return the df."""
    df[column] = df[column].map(normalise_name)
    return df
