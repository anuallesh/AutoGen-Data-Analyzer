"""Interactive chart from chart_data.csv (first column = x, the rest = values)."""
from io import BytesIO

import re

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from matplotlib.figure import Figure


def requested_kind(question):
    """The chart type named in the question, or None."""
    q = question.lower()
    if re.search(r"\bhistogram", q):
        return "histogram"
    if re.search(r"\bbox[ -]?(plot|chart)", q):
        return "box"
    # These need the raw data, so the agent's own picture is shown
    if re.search(r"\b(heat ?map|donut|doughnut|area|stacked|violin)\b", q):
        return "picture"
    for pattern, kind in ((r"\bpie\b", "pie"), (r"\bscatter", "scatter"),
                          (r"\bhorizontal\b", "horizontal bar"),
                          (r"\bline (chart|graph|plot)\b", "line"),
                          (r"\bbar (chart|graph|plot)\b", "bar")):
        if re.search(pattern, q):
            return kind
    return None


def draw(data, kind, title, color, x_label, y_label):
    x_name = data.columns[0]
    series = data.select_dtypes("number").columns.drop(x_name, errors="ignore")
    figure = Figure(figsize=(10, 5))
    axes = figure.subplots()
    colors = [color, "#ff7f0e", "#2ca02c", "#d62728"]

    if kind == "pie":
        axes.pie(data[series[0]], labels=data[x_name].astype(str), autopct="%1.1f%%")
    elif kind == "scatter":
        for i, name in enumerate(series):
            axes.scatter(data[x_name], data[name], label=name, color=colors[i % 4])
    elif kind == "horizontal bar":
        axes.barh(data[x_name].astype(str), data[series[0]], color=color)
        axes.invert_yaxis()
        x_label, y_label = y_label, x_label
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
        if len(series) > 1 and kind != "horizontal bar":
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
    elif kind == "horizontal bar":
        figure.add_trace(go.Bar(x=data[series[0]], y=data[x_name].astype(str),
                                orientation="h", marker_color=color))
        figure.update_traces(hovertemplate="%{y}<br>%{x:,.2f}")
        figure.update_layout(xaxis_title=y_label, yaxis_title=x_label,
                             yaxis_autorange="reversed")
    else:
        for i, name in enumerate(series):
            if kind == "bar":
                figure.add_trace(go.Bar(x=data[x_name], y=data[name], name=name,
                                        marker_color=colors[i % 4]))
            else:
                mode = "markers" if kind == "scatter" else "lines+markers"
                dash = "dash" if name == "Forecast" else "solid"
                figure.add_trace(go.Scatter(x=data[x_name], y=data[name], name=name,
                                            mode=mode,
                                            line=dict(color=colors[i % 4], dash=dash)))
        figure.update_traces(hovertemplate="%{x}<br>%{y:,.2f}")
        figure.update_layout(xaxis_title=x_label, yaxis_title=y_label)

    figure.update_layout(title=title)
    return figure


def mentioned(question, columns):
    """Columns named in the question; longer names are matched first."""
    text, found = question.lower().replace("-", " "), []
    for column in sorted(columns, key=len, reverse=True):
        pattern = rf"\b{re.escape(str(column).lower().replace('-', ' '))}s?\b"
        if re.search(pattern, text):
            found.append(column)
            text = re.sub(pattern, " ", text)
    return found


def spread_chart(raw, kind, original, run_id, question):
    """Interactive histogram or box plot, drawn from every row."""
    numbers = list(raw.select_dtypes("number").columns)
    if not numbers:
        st.image(original)
        return original
    named = mentioned(question, raw.columns)
    # Prefer the column in the question, and skip ID-like columns otherwise
    ordinary = [c for c in numbers if not re.search(r"\b(id|code)\b", str(c).lower())]
    value_start = next((c for c in named if c in numbers), (ordinary or numbers)[0])
    groups = ["(none)"] + [c for c in raw.columns if c not in numbers and raw[c].nunique() <= 30]
    group_start = next((c for c in named if c in groups), "(none)")

    holder = st.empty()
    with st.expander("Edit this chart"):
        value = st.selectbox("Values", numbers, numbers.index(value_start), key=f"v{run_id}")
        title_box = st.text_input("Title (optional)", "", key=f"st{run_id}")
        color = st.color_picker("Colour", "#1f77b4", key=f"sc{run_id}")
        if kind == "box":
            group = st.selectbox("Group by", groups, groups.index(group_start), key=f"g{run_id}")
            log = st.checkbox("Log scale (helps with very large values)", key=f"l{run_id}")
        else:
            bins = st.slider("Number of bars", 5, 100, 30, key=f"b{run_id}")
            group, log = "(none)", False

    if kind == "box":
        title = title_box or (f"{value} by {group}" if group != "(none)" else f"Spread of {value}")
        x = None if group == "(none)" else raw[group]
        figure = go.Figure(go.Box(x=x, y=raw[value], name=str(value), marker_color=color))
        figure.update_layout(yaxis_title=str(value), yaxis_type="log" if log else "linear")
        changed = (value, group, log) != (value_start, group_start, False)
    else:
        title = title_box or f"Distribution of {value}"
        figure = go.Figure(go.Histogram(x=raw[value], nbinsx=bins, marker_color=color))
        figure.update_layout(xaxis_title=str(value), yaxis_title="Count")
        changed = (value, bins) != (value_start, 30)

    figure.update_layout(title=title)
    holder.plotly_chart(figure)
    if not (changed or title_box or color != "#1f77b4"):
        return original

    # Redraw as a picture so the Word report matches the edits
    image_figure = Figure(figsize=(10, 5))
    axes = image_figure.subplots()
    if kind == "histogram":
        axes.hist(raw[value].dropna(), bins=bins, color=color)
        axes.set_xlabel(str(value))
        axes.set_ylabel("Count")
    else:
        if group == "(none)":
            names, values = [str(value)], [raw[value].dropna()]
        else:
            parts = list(raw.dropna(subset=[value]).groupby(group)[value])
            names, values = [str(n) for n, _ in parts], [v for _, v in parts]
        axes.boxplot(values)
        axes.set_xticks(range(1, len(names) + 1), names)
        axes.set_yscale("log" if log else "linear")
        axes.set_ylabel(str(value))
    axes.set_title(title)
    image_figure.tight_layout()
    image = BytesIO()
    image_figure.savefig(image, format="png")
    return image.getvalue()


def edit_chart(data, original, run_id, question="", raw=None):
    """Show the chart with its editing controls. Returns the image for the report."""
    series = []
    if data is not None and not data.empty:
        x_name = data.columns[0]
        series = data.select_dtypes("number").columns.drop(x_name, errors="ignore")
    wanted = requested_kind(question)
    if wanted in ("histogram", "box"):
        if raw is None:
            st.image(original)
            return original
        return spread_chart(raw, wanted, original, run_id, question)
    if len(series) == 0 or wanted == "picture":
        st.image(original)
        return original

    holder = st.empty()  # the chart stays above its controls
    with st.expander("Edit this chart"):
        # Forecasts and dates start as lines, categories start as bars
        is_time = "Forecast" in series or str(x_name).lower() in ("month", "date", "year")
        kinds = ["line", "bar"] if is_time else ["bar", "line"]
        kinds.append("scatter")
        if len(series) == 1:
            kinds.append("horizontal bar")
            if len(data) <= 12 and (data[series[0]] >= 0).all():
                kinds.append("pie")
        if wanted in kinds:  # start with the type the user asked for
            kinds.remove(wanted)
            kinds.insert(0, wanted)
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