import pandas as pd


def clean(df):
    cleaned = df.copy()

    for column in cleaned.columns:
        if "date" in column.lower():
            cleaned[column] = pd.to_datetime(df[column], dayfirst=True, errors="coerce")

    duplicates_removed = int(cleaned.duplicated().sum())
    cleaned = cleaned.drop_duplicates()

    missing_before = int(cleaned.isna().sum().sum())

    numeric_columns = cleaned.select_dtypes(include="number").columns
    for column in numeric_columns:
        if cleaned[column].isna().any():
            cleaned[column] = cleaned[column].fillna(cleaned[column].median())

    text_columns = cleaned.select_dtypes(include=["object", "string"]).columns
    for column in text_columns:
        cleaned[column] = cleaned[column].fillna("Unknown")

    missing_filled = missing_before - int(cleaned.isna().sum().sum())

    report = {
        "duplicates_removed": duplicates_removed,
        "missing_filled": missing_filled,
    }
    return cleaned, report
