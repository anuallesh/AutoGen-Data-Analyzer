import asyncio
import shutil
from pathlib import Path

from autogen_agentchat.agents import AssistantAgent, CodeExecutorAgent
from autogen_agentchat.conditions import MaxMessageTermination, TextMentionTermination
from autogen_agentchat.messages import TextMessage
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_core import CancellationToken
from autogen_ext.code_executors.docker import DockerCommandLineCodeExecutor

from llm import get_client


DATA_FILE = "superstore.csv"
WORK_DIR = Path("coding")

# The DataCleaner agent always runs this code
CLEANING_TASK = """```python
from clean import clean
clean("data.csv")
```"""

SYSTEM_MESSAGE = """You are a data analyst. The data is in the file {name}.
The CSV file uses UTF-8 encoding.
Columns: {columns}
To answer a question, reply with ONE ```python``` code block that uses pandas
and prints the result. Then wait for the output. Never guess values.
If the user asks for a chart, write matplotlib code in the ONE ```python``` code block.
The chart code must call matplotlib.use("Agg") before pyplot is imported or used,
save the chart as chart.png in the current folder, never call plt.show(),
and print "Chart saved" at the end of the code.
Whenever you save chart.png, also save the plotted numbers to
chart_data.csv with to_csv(index=False). The first column must be the x
values and the other columns must be numbers.
For a forecast, do not write your own model. Reply with a python code
block that runs: from forecast import forecast, then
forecast(FILE, DATE_COLUMN, SALES_COLUMN) using the real file and column
names. Then report both error values and the 12 forecast values exactly as
printed. Never name a method other than linear regression.
If the code fails, fix it and send it again.
After you see the output, explain the answer in simple words and end with TERMINATE.
In your final explanation,For chart requests, also print key numbers from the plotted data, such as
the lowest and highest values. In the final answer, describe what the data
shows using those numbers. Do not say the chart was created or saved. never mention file names such as chart.png.
Do not add a currency symbol unless the data itself shows one.Never write TERMINATE in the same message as code."""

REPORT_MESSAGE = """You write the key findings for a data report.
You get a question, the code output and the analyst's answer.
Reply with exactly 3 short bullet points, each starting with "- ".
Use only facts and numbers that appear in the text you are given.
Do not guess causes. If there is little to say, give fewer bullets.Do not repeat the answer line by line. Say which value is highest, which is
lowest and how they rank. Do not calculate new numbers.Do not repeat the answer or mention that a chart was created or saved."""


async def write_findings(model_client, question, messages):
    """Agent 4: ReportGenerator. Returns its message, or None."""
    output = "\n".join(str(m.content) for m in messages if m.source == "CodeExecutor")
    answers = [str(m.content) for m in messages if m.source == "DataAnalyzer"]
    if not output or not answers:
        return None

    reporter = AssistantAgent(
        "ReportGenerator", model_client=model_client, system_message=REPORT_MESSAGE
    )
    task = f"Question: {question}\n\nCode output:\n{output}\n\nAnswer:\n{answers[-1]}"
    try:
        response = await reporter.on_messages(
            [TextMessage(content=task, source="user")], CancellationToken()
        )
    except Exception as exc:  # keep the answer even if this extra call fails
        print(f"ReportGenerator failed: {exc}")
        return None
    return response.chat_message


async def run_question(question, data_file=DATA_FILE):
    import pandas as pd

    WORK_DIR.mkdir(exist_ok=True)
    for script in ("clean.py", "forecast.py"):
        shutil.copy(Path(__file__).resolve().with_name(script), WORK_DIR / script)
    data_path = Path(data_file)

    if data_path.suffix.lower() == ".csv":
        try:
            df = pd.read_csv(data_path, encoding="utf-8")
        except UnicodeDecodeError:
            df = pd.read_csv(data_path, encoding="latin-1")
    else:
        df = pd.read_excel(data_path)

    df.to_csv(WORK_DIR / "data.csv", index=False, encoding="utf-8")
    name = "cleaned.csv"
    (WORK_DIR / name).unlink(missing_ok=True)  # never reuse an old file

    async with DockerCommandLineCodeExecutor(
        image="data-analyzer", work_dir=WORK_DIR, timeout=60
    ) as executor:
        # Agent 1: DataCleaner (fixed rules, no Gemini call)
        cleaner = CodeExecutorAgent("DataCleaner", code_executor=executor)
        response = await cleaner.on_messages(
            [TextMessage(content=CLEANING_TASK, source="user")], CancellationToken()
        )
        cleaning = response.chat_message
        if not (WORK_DIR / name).is_file():
            raise RuntimeError(f"Data cleaning failed:\n{cleaning.content}")
        columns = ", ".join(pd.read_csv(WORK_DIR / name, nrows=0).columns)

        # Agents 2 and 3: DataAnalyzer and CodeExecutor
        model_client = get_client()
        try:
            analyzer = AssistantAgent(
                "DataAnalyzer",
                model_client=model_client,
                system_message=SYSTEM_MESSAGE.format(name=name, columns=columns),
            )
            runner = CodeExecutorAgent("CodeExecutor", code_executor=executor)

            stop = TextMentionTermination(
                "TERMINATE", sources=["DataAnalyzer"]
            ) | MaxMessageTermination(8)
            team = RoundRobinGroupChat([analyzer, runner], termination_condition=stop)

            result = await team.run(task=question)
            findings = await write_findings(model_client, question, result.messages)
            extra = [findings] if findings else []
            return [cleaning, *result.messages, *extra]
        finally:
            await model_client.close()


async def main():
    question = input("Ask a question about your data: ")
    messages = await run_question(question)

    for message in messages:
        print(f"[{message.source}]\n{message.content}")


if __name__ == "__main__":
    asyncio.run(main())
