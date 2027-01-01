"""Run by the FeatureEngineer agent: add_features("cleaned.csv")"""
import pandas as pd

from forecast import parse_dates

DATE_PATTERN = r"^\s*(\d{4}-\d{1,2}-\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{4})"


def add_features(path, output="features.csv"):
    df = pd.read_csv(path)
    added = []
    print("Feature report")

    for column in list(df.columns):
        if pd.api.types.is_numeric_dtype(df[column]):
            continue
        values = df[column].dropna().astype(str)
        values = values[values != "Unknown"]
        if values.empty or values.str.match(DATE_PATTERN).mean() < 0.9:
            continue
        try:
            dates = parse_dates(values).reindex(df.index)
        except ValueError:
            print(f"- {column}: mixed date formats, no date columns added")
            continue

        parts = {
            "Year": dates.dt.year.astype("Int64"),
            "Month": dates.dt.month.astype("Int64"),
            "Quarter": dates.dt.quarter.astype("Int64"),
            "Weekday": dates.dt.day_name(),
        }
        for part, result in parts.items():
            name = f"{column} {part}"
            if name not in df.columns:
                df[name] = result
                added.append(name)

    df.to_csv(output, index=False, encoding="utf-8")
    if added:
        print(f"- Columns added: {', '.join(added)}")
    else:
        print("- No date columns found, so no new columns were added")