"""Offline tests: no Gemini, Docker or network calls."""
import pandas as pd

from clean import clean
from conftest import ROOT
from forecast import forecast
from pdf_loader import load_pdf
from predict import predict


def test_clean_messy_file(tmp_path):
    output = tmp_path / "cleaned.csv"
    clean(ROOT / "messy.csv", output)
    result = pd.read_csv(output)

    assert not result.duplicated().any()
    assert pd.api.types.is_numeric_dtype(result["Sales"])
    assert result["Sales"].sum() == 2600
    assert result["Product"].isna().sum() == 0
    assert "Unknown" in set(result["Product"])


def test_forecast_with_missing_month(tmp_path, monkeypatch, capsys):
    months = pd.date_range("2015-01-01", periods=36, freq="MS")
    kept = months[months != pd.Timestamp("2016-06-01")]
    pd.DataFrame({"Date": kept.strftime("%Y-%m-%d"), "Sales": 100.0}).to_csv(
        tmp_path / "data.csv", index=False
    )
    monkeypatch.chdir(tmp_path)

    forecast("data.csv", "Date", "Sales")

    table = pd.read_csv("chart_data.csv")
    assert table["Forecast"].count() == 12
    assert table["Past sales"].count() == 36
    assert table.loc[table["Month"] == "2016-06-01", "Past sales"].item() == 0
    assert "Forecast:" in capsys.readouterr().out
    assert (tmp_path / "chart.png").stat().st_size > 0


def test_predict_salary(capsys):
    predict(ROOT / "salary_data.csv", "Salary", {"YearsExperience": 12})
    output = capsys.readouterr().out

    assert "Predicted Salary: 139,191.75" in output
    assert "outside the data" in output


def test_load_pdf():
    data = load_pdf(ROOT / "sales_test.pdf")
    assert data.shape == (60, 5)

    sales = pd.to_numeric(data["Sales"].str.replace(",", ""))
    totals = sales.groupby(data["Product"]).sum()
    assert totals.to_dict() == {
        "Laptop": 2_700_000,
        "Phone": 720_000,
        "Tablet": 1_200_000,
    }