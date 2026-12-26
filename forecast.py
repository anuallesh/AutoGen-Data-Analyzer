"""Monthly sales forecast. The agent calls: forecast("data.csv", date_col, sales_col)"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression


def parse_dates(column):
    # Try one format for the whole column, so day and month are never mixed up
    for fmt in ("ISO8601", "%d/%m/%Y", "%m/%d/%Y", "%d-%m-%Y"):
        try:
            return pd.to_datetime(column, format=fmt)
        except (ValueError, TypeError):
            continue
    raise ValueError(f"Could not read the dates in column '{column.name}'")


def features(positions, months):
    # Time trend plus one 0/1 column for each month
    one_hot = np.eye(12)[np.asarray(months) - 1]
    return np.column_stack([positions, one_hot])


def fit_predict(train, future_index):
    model = LinearRegression()
    model.fit(features(np.arange(len(train)), train.index.month), train.values)
    positions = np.arange(len(train), len(train) + len(future_index))
    return model.predict(features(positions, future_index.month))


def forecast(path, date_col, sales_col):
    df = pd.read_csv(path)
    dates = parse_dates(df[date_col])
    monthly = pd.Series(df[sales_col].values, index=dates).resample("MS").sum()

    if len(monthly) < 24:
        print("Not enough data: at least 24 months are needed.")
        return

    # Test on the last 12 months
    train, test = monthly[:-12], monthly[-12:]
    model_mae = np.mean(np.abs(test.values - fit_predict(train, test.index)))
    baseline_mae = np.mean(np.abs(test.values - train[-12:].values))
    print(f"Model mean absolute error: {model_mae:,.2f}")
    print(f"Same-month-last-year mean absolute error: {baseline_mae:,.2f}")

    # Train on everything and forecast 12 months
    future = pd.date_range(monthly.index[-1], periods=13, freq="MS")[1:]
    predicted = pd.Series(fit_predict(monthly, future), index=future)
    print("Forecast:")
    for month, value in predicted.items():
        print(f"{month:%b %Y}: {value:,.2f}")

    # Save the plotted numbers so the app can redraw the chart
    table = pd.concat([monthly.rename("Past sales"), predicted.rename("Forecast")], axis=1)
    table.index = table.index.strftime("%Y-%m-%d")
    table.index.name = "Month"
    table.reset_index().to_csv("chart_data.csv", index=False)

    plt.figure(figsize=(10, 5))
    plt.plot(monthly.index, monthly.values, label="Past sales")
    plt.plot(predicted.index, predicted.values, "--", label="Forecast")
    plt.title("Sales forecast for the next 12 months")
    plt.ylabel(sales_col)
    plt.legend()
    plt.tight_layout()
    plt.savefig("chart.png")
    print("Chart saved")