import asyncio
import re
from pathlib import Path

import pandas as pd
import streamlit as st

from team import run_question


PROJECT_DIR = Path(__file__).resolve().parent
WORK_DIR = PROJECT_DIR / "coding"
DATA_PATH = WORK_DIR / "data.csv"
CHART_PATH = WORK_DIR / "chart.png"

st.set_page_config(page_title="AutoGen Data Analyzer", layout="wide")
st.title("AutoGen Data Analyzer")

uploaded_file = st.file_uploader("Upload a CSV or Excel file", type=["csv", "xlsx"])

data_frame = None
if uploaded_file is not None:
    try:
        if uploaded_file.name.lower().endswith(".csv"):
            try:
                data_frame = pd.read_csv(uploaded_file, encoding="utf-8")
            except UnicodeDecodeError:
                uploaded_file.seek(0)
                data_frame = pd.read_csv(uploaded_file, encoding="latin-1")
        else:
            data_frame = pd.read_excel(uploaded_file)

        WORK_DIR.mkdir(exist_ok=True)
        data_frame.to_csv(DATA_PATH, index=False, encoding="utf-8")

        st.subheader("Uploaded data")
        st.write("Columns:", ", ".join(data_frame.columns.astype(str)))
        st.dataframe(data_frame.head(5), use_container_width=True)
    except Exception as exc:
        st.error(str(exc))

question = st.text_area("Ask a question about your data:")

if st.button("Analyze", disabled=uploaded_file is None or data_frame is None):
    if not question.strip():
        st.error("Please enter a question.")
    else:
        CHART_PATH.unlink(missing_ok=True)

        try:
            with st.spinner("Analyzing your data..."):
                messages = asyncio.run(run_question(question.strip(), str(DATA_PATH)))

            code = ""
            for message in messages:
                if getattr(message, "source", "") == "DataAnalyzer":
                    match = re.search(
                        r"```python\s*(.*?)```",
                        str(message.content),
                        re.DOTALL | re.IGNORECASE,
                    )
                    if match:
                        code = match.group(1).strip()

            output = "\n".join(
                str(message.content)
                for message in messages
                if getattr(message, "source", "") == "CodeExecutor"
            ).strip()

            final_answer = ""
            for message in reversed(messages):
                if getattr(message, "source", "") == "DataAnalyzer":
                    final_answer = re.sub(
                        r"```python\s*.*?```",
                        "",
                        str(message.content),
                        flags=re.DOTALL | re.IGNORECASE,
                    )
                    final_answer = re.sub(r"\bTERMINATE\b", "", final_answer).strip()
                    if final_answer:
                        break

            if not final_answer:
                final_answer = "The analysis finished, but no final answer was produced."

            st.subheader("Final answer")
            st.write(final_answer)

            with st.expander("Generated code and output"):
                if code:
                    st.markdown("**Generated code**")
                    st.code(code, language="python")
                else:
                    st.write("No Python code was generated.")

                st.markdown("**Output**")
                st.text(output if output else "No code output was produced.")

            if CHART_PATH.is_file():
                st.subheader("Chart")
                st.image(str(CHART_PATH), caption="chart.png")

        except Exception as exc:
            st.error(str(exc))
