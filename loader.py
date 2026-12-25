import pandas as pd


def load_csv(path):
    try:
        return pd.read_csv(path, encoding="utf-8")
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin-1")


def summarize(df):
    return (
        f"Row count: {len(df)}\n"
        f"Columns and dtypes:\n{df.dtypes.to_string()}\n"
        f"First 5 rows:\n{df.head(5).to_string(index=False)}"
    )
