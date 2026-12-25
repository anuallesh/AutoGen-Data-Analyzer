import pandas as pd

df = pd.read_csv("superstore.csv", encoding="latin-1")
df["Order Date"] = pd.to_datetime(df["Order Date"], dayfirst=True)
print(df.groupby("Product Name")["Sales"].sum().idxmax())
print(df.groupby("Region")["Sales"].sum().round(2))
print(df.groupby(df["Order Date"].dt.year)["Sales"].sum().round(2))