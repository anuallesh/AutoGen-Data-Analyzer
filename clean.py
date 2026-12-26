"""Fixed cleaning rules, run by the DataCleaner agent: clean("data.csv")"""
import pandas as pd


def clean(path, output="cleaned.csv"):
    df = pd.read_csv(path)
    rows, cols = df.shape
    print("Cleaning report")

    # Remove extra spaces from column names and text values
    df.columns = df.columns.str.strip()
    text_columns = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    for column in text_columns:
        df[column] = df[column].map(lambda v: v.strip() if isinstance(v, str) else v)
        df[column] = df[column].replace("", float("nan"))

    # Remove empty rows, empty columns and exact duplicate rows
    df = df.dropna(how="all").dropna(axis=1, how="all")
    empty_rows = rows - len(df)
    duplicates = int(df.duplicated().sum())
    df = df.drop_duplicates()
    print(f"- Empty rows removed: {empty_rows}")
    print(f"- Empty columns removed: {cols - df.shape[1]}")
    print(f"- Duplicate rows removed: {duplicates}")

    # Turn text such as "1,200" into numbers, only if every value is a number
    for column in [c for c in text_columns if c in df.columns]:
        values = df[column].dropna().astype(str)
        if values.str.match(r"0\d").any():  # keep codes such as 00501 as text
            continue
        if values.str.fullmatch(r"-?(\d+|\d{1,3}(,\d{3})+)(\.\d+)?").all():
            df[column] = pd.to_numeric(df[column].str.replace(",", ""))
            print(f"- Converted to numbers: {column}")

    # Fill missing text; leave missing numbers so totals are not invented
    for column in df.columns:
        missing = int(df[column].isna().sum())
        if not missing:
            continue
        if pd.api.types.is_numeric_dtype(df[column]):
            print(f"- {column}: {missing} missing numbers left empty")
        else:
            df[column] = df[column].fillna("Unknown")
            print(f"- {column}: {missing} missing values filled with 'Unknown'")

    df.to_csv(output, index=False, encoding="utf-8")
    print(f"- Rows: {rows} before, {len(df)} after")
