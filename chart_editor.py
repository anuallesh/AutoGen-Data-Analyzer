"""Interactive chart from chart_data.csv (first column = x, the rest = values)."""
from io import BytesIO

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from matplotlib.figure import Figure


def draw(data, kind, title, color, x_label, y_label):
    x_name = data.columns[0]
    series = data.select_dtypes("number").columns.drop(x_name, errors="ignore")
    figure = Figure(figsize=(10, 5))
    axes = figure.subplots()
    colors = [color, "#ff7f0e", "#2ca02c", "#d62728"]

    if kind == "pie":
        axes.pie(data[series[0]], labels=data[x_name].astype(str), autopct="%1.1f%%")
    elif kind == "bar":
        width = 0.8 / len(series)
        for i, name in enumerate(series):
            positions = [p - 0.4 + width * (i + 0.5) for p in range(len(data))]
            axes.bar(positions, data[name], width, label=name, color=colors[i % 4])
        step = max(1, len(data) // 15)  # avoid crowded labels
        axes.set_xticks(range(0, len(data), step))
        axes.set_xticklabels(data[x_name].astype(str).iloc[::step], rotation=45, ha="right")
    else:
        x = data[x_name]
        if not pd.api.types.is_numeric_dtype(x):
            try:
                x = pd.to_datetime(x, format="ISO8601")
            except (ValueError, TypeError):
                x = x.astype(str)
        for i, name in enumerate(series):
            line = "--" if name == "Forecast" else "-"
            axes.plot(x, data[name], line, label=name, color=colors[i % 4])

    axes.set_title(title)
    if kind != "pie":
        axes.set_xlabel(x_label)
        axes.set_ylabel(y_label)
        if len(series) > 1:
            axes.legend()
    figure.tight_layout()
    image = BytesIO()
    figure.savefig(image, format="png")
    return image.getvalue()


def interactive(data, kind, title, color, x_label, y_label):
    """Plotly version: hover to see values, drag to zoom."""
    x_name = data.columns[0]
    series = data.select_dtypes("number").columns.drop(x_name, errors="ignore")
    colors = [color, "#ff7f0e", "#2ca02c", "#d62728"]
    figure = go.Figure()

    if kind == "pie":
        figure.add_trace(go.Pie(labels=data[x_name].astype(str), values=data[series[0]]))
    else:
        for i, name in enumerate(series):
            if kind == "bar":
                figure.add_trace(go.Bar(x=data[x_name], y=data[name], name=name,
                                        marker_color=colors[i % 4]))
            else:
                dash = "dash" if name == "Forecast" else "solid"
                figure.add_trace(go.Scatter(x=data[x_name], y=data[name], name=name,
                                            mode="lines+markers",
                                            line=dict(color=colors[i % 4], dash=dash)))
        figure.update_traces(hovertemplate="%{x}<br>%{y:,.2f}")
        figure.update_layout(xaxis_title=x_label, yaxis_title=y_label)

    figure.update_layout(title=title)
    return figure


def edit_chart(data, original, run_id):
    """Show the chart with its editing controls. Returns the image for the report."""
    series = []
    if data is not None and not data.empty:
        x_name = data.columns[0]
        series = data.select_dtypes("number").columns.drop(x_name, errors="ignore")
    if len(series) == 0:
        st.image(original)
        return original

    holder = st.empty()  # the chart stays above its controls
    with st.expander("Edit this chart"):
        # Forecasts and dates start as lines, categories start as bars
        is_time = "Forecast" in series or str(x_name).lower() in ("month", "date", "year")
        kinds = ["line", "bar"] if is_time else ["bar", "line"]
        if len(series) == 1 and len(data) <= 12 and (data[series[0]] >= 0).all():
            kinds.append("pie")
        default_title = f"{', '.join(series)} by {x_name}"

        kind = st.selectbox("Chart type", kinds, key=f"kind{run_id}")
        title = st.text_input("Title", default_title, key=f"title{run_id}")
        color = st.color_picker("Main colour", "#1f77b4", key=f"color{run_id}")
        x_label = st.text_input("X-axis label", str(x_name), key=f"x{run_id}")
        y_label = st.text_input("Y-axis label", str(series[0]), key=f"y{run_id}")
        count = len(data)
        if len(data) > 2:
            count = st.slider("Show the last N points", 2, len(data), len(data), key=f"n{run_id}")

    shown = data.tail(count)
    holder.plotly_chart(interactive(shown, kind, title, color, x_label, y_label))

    changed = (kind, title, color, x_label, y_label, count) != (
        kinds[0], default_title, "#1f77b4", str(x_name), str(series[0]), len(data))
    if changed:
        return draw(shown, kind, title, color, x_label, y_label)
    return original