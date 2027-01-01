import asyncio
import re
from datetime import date
from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st
from docx import Document
from docx.shared import Inches

from chart_editor import edit_chart
from data_loader import load_file
from team import SPECIALISTS, run_question


PROJECT_DIR = Path(__file__).resolve().parent
WORK_DIR = PROJECT_DIR / "coding"
CHART_PATH = WORK_DIR / "chart.png"
CHART_DATA_PATH = WORK_DIR / "chart_data.csv"

st.set_page_config(page_title="AutoGen Data Analyzer", layout="wide")
st.title("AutoGen Data Analyzer")

def add_answer(doc, text):
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        style = None
        if line.startswith(("- ", "* ")):
            style, line = "List Bullet", line[2:]
        paragraph = doc.add_paragraph(style=style)
        for i, part in enumerate(line.split("**")):
            paragraph.add_run(part.replace("`", "")).bold = i % 2 == 1


for key, default in {
    "question": "",
    "final_answer": "",
    "chart_bytes": None,
    "chart_data": None,
    "cleaning_report": "",
    "findings": "",
    "chart_request": "",
    "raw_data": None,
    "run_id": 0,
    "dataset_name": "",
    "generated_code": "",
    "code_output": "",
    "agents_used": "",
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


def create_word_report(question, answer, dataset_name, chart_bytes, findings=""):
    document = Document()
    document.add_heading("AutoGen Data Analyzer Report", level=1)
    document.add_paragraph(f"Date: {date.today().isoformat()}")
    document.add_paragraph(f"Dataset: {dataset_name}")

    document.add_heading("Question", level=2)
    document.add_paragraph(question)

    document.add_heading("Answer", level=2)
    add_answer(document, answer)

    if findings:
        document.add_heading("Key findings", level=2)
        add_answer(document, findings)

    if chart_bytes:
        document.add_heading("Chart", level=2)
        document.add_picture(BytesIO(chart_bytes), width=Inches(6))

    output = BytesIO()
    document.save(output)
    return output.getvalue()


uploaded_file = st.file_uploader("Upload a CSV, Excel or PDF file", type=["csv", "xlsx", "pdf"])

if uploaded_file is not None:
    upload_id = (uploaded_file.name, uploaded_file.size)
    if st.session_state.get("_last_upload_id") != upload_id:
        st.session_state["_last_upload_id"] = upload_id
        st.session_state["question"] = ""
        st.session_state["final_answer"] = ""
        st.session_state["chart_bytes"] = None
        st.session_state["chart_data"] = None
        st.session_state["cleaning_report"] = ""
        st.session_state["findings"] = ""
        st.session_state["dataset_name"] = ""
        st.session_state["generated_code"] = ""
        st.session_state["code_output"] = ""
        st.session_state["agents_used"] = ""
        CHART_PATH.unlink(missing_ok=True)

data_frame = None
if uploaded_file is not None:
    try:
        WORK_DIR.mkdir(exist_ok=True)
        upload_path = WORK_DIR / f"upload{Path(uploaded_file.name).suffix.lower()}"
        upload_path.write_bytes(uploaded_file.getvalue())
        data_frame = load_file(upload_path)

        st.subheader("Uploaded data")
        st.write("Columns:", ", ".join(data_frame.columns.astype(str)))
        st.dataframe(data_frame.head(5), use_container_width=True)
    except Exception as exc:
        st.error(str(exc))

question = st.text_area(
    "Ask a question about your data:",
    value=st.session_state["question"],
)
st.session_state["question"] = question

if st.button("Analyze", disabled=uploaded_file is None or data_frame is None):
    if not question.strip():
        st.error("Please enter a question.")
    else:
        CHART_PATH.unlink(missing_ok=True)
        CHART_DATA_PATH.unlink(missing_ok=True)

        try:
            with st.spinner("Analyzing your data..."):
                messages = asyncio.run(run_question(question.strip(), str(upload_path)))

            code = ""
            for message in messages:
                if getattr(message, "source", "") in SPECIALISTS:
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
                if getattr(message, "source", "") in SPECIALISTS:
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

            chart_bytes = CHART_PATH.read_bytes() if CHART_PATH.is_file() else None

            chart_data = None
            if chart_bytes and CHART_DATA_PATH.is_file():
                chart_data = pd.read_csv(CHART_DATA_PATH)

            st.session_state["chart_data"] = chart_data
            st.session_state["chart_request"] = question.strip()
            cleaned_path = WORK_DIR / "features.csv"
            st.session_state["raw_data"] = (
                pd.read_csv(cleaned_path) if cleaned_path.is_file() else None
            )
            st.session_state["findings"] = "\n".join(
                str(message.content)
                for message in messages
                if getattr(message, "source", "") == "ReportGenerator"
            ).strip()
            st.session_state["cleaning_report"] = "\n".join(
                str(message.content)
                for message in messages
                if getattr(message, "source", "")
                in ("DataLoader", "DataCleaner", "FeatureEngineer")
            ).strip()
            st.session_state["agents_used"] = " → ".join(
                dict.fromkeys(m.source for m in messages if m.source != "user")
            )
            st.session_state["run_id"] += 1
            st.session_state["question"] = question.strip()
            st.session_state["final_answer"] = final_answer
            st.session_state["chart_bytes"] = chart_bytes
            st.session_state["dataset_name"] = uploaded_file.name
            st.session_state["generated_code"] = code
            st.session_state["code_output"] = output

        except Exception as exc:
            st.error(str(exc))

if st.session_state["final_answer"]:
    if st.session_state["agents_used"]:
        st.caption(f"Agents used: {st.session_state['agents_used']}")

    st.subheader("Final answer")
    st.write(st.session_state["final_answer"])

    if st.session_state["findings"]:
        st.subheader("Key findings")
        st.markdown(st.session_state["findings"].replace("$", "\\$"))

    if st.session_state["cleaning_report"]:
        with st.expander("Data loading, cleaning and features"):
            st.text(st.session_state["cleaning_report"])

    with st.expander("Generated code and output"):
        if st.session_state["generated_code"]:
            st.markdown("**Generated code**")
            st.code(st.session_state["generated_code"], language="python")
        else:
            st.write("No Python code was generated.")

        st.markdown("**Output**")
        st.text(st.session_state["code_output"] or "No code output was produced.")

    chart_image = st.session_state["chart_bytes"]
    if chart_image:
        st.subheader("Chart")
        chart_image = edit_chart(
            st.session_state["chart_data"], chart_image, st.session_state["run_id"],
            st.session_state["chart_request"],
            st.session_state["raw_data"],
        )

    report = create_word_report(
        st.session_state["question"],
        st.session_state["final_answer"],
        st.session_state["dataset_name"] or "data.csv",
        chart_image,
        st.session_state["findings"],
    )
    st.download_button(
        "Download report",
        data=report,
        file_name="analysis_report.docx",
        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )
