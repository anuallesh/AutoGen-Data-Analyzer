"""Used by the Predictor agent: predict("data.csv", target, {column: value})"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder


def predict(path, target, inputs):
    """Predict one value of a number column with linear regression."""
    df = pd.read_csv(path)
    columns = list(inputs)
    missing = [c for c in columns + [target] if c not in df.columns]
    if missing:
        print(f"Columns not found: {missing}")
        return
    if not columns or target in columns:
        print("Give at least one input column that is different from the target.")
        return
    if not pd.api.types.is_numeric_dtype(df[target]):
        print(f"'{target}' is not a number column, so it cannot be predicted.")
        return

    data = df[columns + [target]].dropna()
    if len(data) < 10:
        print("Not enough data: at least 10 complete rows are needed.")
        return

    x, y = data[columns], data[target]
    text = [c for c in columns if not pd.api.types.is_numeric_dtype(x[c])]
    encoder = ColumnTransformer(
        [("text", OneHotEncoder(handle_unknown="ignore"), text)],
        remainder="passthrough",
    )
    model = make_pipeline(encoder, LinearRegression())

    # Test the model on rows it has not seen
    folds = KFold(n_splits=5, shuffle=True, random_state=42)
    model_mae = np.mean(np.abs(y - cross_val_predict(model, x, y, cv=folds)))
    average_mae = np.mean(np.abs(y - y.mean()))

    model.fit(x, y)
    value = model.predict(pd.DataFrame([inputs])[columns])[0]
    print(f"Predicted {target}: {value:,.2f}")
    print(f"Model mean absolute error: {model_mae:,.2f}")
    print(f"Guessing the average, mean absolute error: {average_mae:,.2f}")
    if model_mae >= average_mae * 0.9:
        print("Warning: the model is not much better than the average, so do not rely on it.")

    for column in columns:
        if column in text:
            if inputs[column] not in set(x[column]):
                print(f"Warning: '{inputs[column]}' does not appear in column {column}.")
        elif not x[column].min() <= inputs[column] <= x[column].max():
            print(
                f"Warning: {column} = {inputs[column]} is outside the data "
                f"({x[column].min()} to {x[column].max()})."
            )