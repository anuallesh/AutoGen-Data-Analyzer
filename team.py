import asyncio
import re
import shutil
from pathlib import Path

from autogen_agentchat.agents import AssistantAgent, CodeExecutorAgent
from autogen_agentchat.conditions import MaxMessageTermination, TextMentionTermination
from autogen_agentchat.messages import TextMessage
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_core import CancellationToken
from autogen_ext.code_executors.docker import DockerCommandLineCodeExecutor

from data_loader import DataLoaderAgent
from llm import get_client


DATA_FILE = "superstore.csv"
WORK_DIR = Path("coding")
SCRIPTS = ("clean.py", "features.py", "forecast.py", "predict.py")
SPECIALISTS = ("DataAnalyzer", "Predictor", "Visualizer")

# The DataCleaner and FeatureEngineer agents always run this code
CLEANING_TASK = """```python
from clean import clean
clean("data.csv")
```"""

FEATURE_TASK = """```python
from features import add_features
add_features("cleaned.csv")
```"""

COMMON_MESSAGE = """The data is in the file {name}.
The CSV file uses UTF-8 encoding.
Columns: {columns}
Reply with ONE ```python``` code block that prints the result.
Then wait for the output. Never guess values.
If the code fails, fix it and send it again.
After you see the output, explain the answer in simple words and end with TERMINATE.
In your final explanation, never mention file names such as chart.png.
Do not add a currency symbol unless the data itself shows one.
Never write TERMINATE in the same message as code."""

CHART_RULES = """The chart code must call matplotlib.use("Agg") before pyplot is imported or used,
save the chart as chart.png in the current folder, never call plt.show(),
and print "Chart saved" at the end of the code.
Whenever you save chart.png, also save the plotted numbers to
chart_data.csv with to_csv(index=False). The first column must be the x
values and the other columns must be numbers.
Also print key numbers from the plotted data, such as the lowest and highest
values. In the final answer, describe what the data shows using those numbers.
Do not say the chart was created or saved."""

ROLE_MESSAGES = {
    "DataAnalyzer": """You are a data analyst. Answer the question with pandas code.""",
    "Visualizer": """You are a data visualization expert. Answer the question
with one matplotlib chart that suits the data.
""" + CHART_RULES,
    "Predictor": """You predict values. Do not write your own model.
For a forecast of future months, run:
from forecast import forecast
forecast(FILE, DATE_COLUMN, SALES_COLUMN)
Then report both error values and the 12 forecast values exactly as printed.
To predict a number for given inputs (for example salary for 12 years), run:
from predict import predict
predict(FILE, TARGET_COLUMN, {{INPUT_COLUMN: value}})
Then report the prediction, both error values and every warning as printed.
Use the real file and column names. The only method is linear regression.
If the question is not about prediction, answer it with pandas code.""",
}

def choose_specialist(question):
    """Pick the agent for the question using keywords (no Gemini call)."""
    q = question.lower()
    if re.search(
        r"\b(forecast\w*|predict\w*|estimat\w*|future|"
        r"next (\d+ )?(month|quarter|year)s?)\b", q
    ):
        return "Predictor"
    if re.search(
        r"\b(charts?|plots?|graphs?|histogram|heat ?map|visuali[sz]\w*|"
        r"scatter|pie|donut|doughnut)\b", q
    ):
        return "Visualizer"
    return "DataAnalyzer"


REPORT_MESSAGE = """You write the key findings for a data report.
You get a question, the code output and the analyst's answer.
Reply with exactly 3 short bullet points, each starting with "- ".
Use only facts and numbers that appear in the text you are given.
Do not guess causes. If there is little to say, give fewer bullets.
Do not repeat the answer or mention that a chart was created or saved."""


async def write_findings(model_client, question, messages):
    """ReportGenerator agent. Returns its message, or None."""
    output = "\n".join(str(m.content) for m in messages if m.source == "CodeExecutor")
    answers = [str(m.content) for m in messages if m.source in SPECIALISTS]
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
    for script in SCRIPTS:
        shutil.copy(Path(__file__).resolve().with_name(script), WORK_DIR / script)
    for old in ("data.csv", "cleaned.csv", "features.csv"):  # never reuse old files
        (WORK_DIR / old).unlink(missing_ok=True)

    start = [TextMessage(content="Load the file.", source="user")]

    # Agent 1: DataLoader (fixed rules)
    loader = DataLoaderAgent(data_file, WORK_DIR / "data.csv")
    loading = (await loader.on_messages(start, CancellationToken())).chat_message

    async with DockerCommandLineCodeExecutor(
        image="data-analyzer", work_dir=WORK_DIR, timeout=60
    ) as executor:

        async def run_fixed(agent_name, task, output):
            agent = CodeExecutorAgent(agent_name, code_executor=executor)
            response = await agent.on_messages(
                [TextMessage(content=task, source="user")], CancellationToken()
            )
            if not (WORK_DIR / output).is_file():
                raise RuntimeError(
                    f"{agent_name} failed:\n{response.chat_message.content}"
                )
            return response.chat_message

        # Agents 2 and 3: DataCleaner and FeatureEngineer (fixed rules)
        cleaning = await run_fixed("DataCleaner", CLEANING_TASK, "cleaned.csv")
        featuring = await run_fixed("FeatureEngineer", FEATURE_TASK, "features.csv")

        name = "features.csv"
        columns = ", ".join(pd.read_csv(WORK_DIR / name, nrows=0).columns)

        # DataAnalyzer, Predictor or Visualizer takes turns with CodeExecutor
        role = choose_specialist(question)
        model_client = get_client()
        try:
            specialist = AssistantAgent(
                role,
                model_client=model_client,
                system_message=(ROLE_MESSAGES[role] + "\n" + COMMON_MESSAGE).format(
                    name=name, columns=columns
                ),
            )
            runner = CodeExecutorAgent("CodeExecutor", code_executor=executor)

            stop = TextMentionTermination(
                "TERMINATE", sources=[role]
            ) | MaxMessageTermination(8)
            team = RoundRobinGroupChat([specialist, runner], termination_condition=stop)

            result = await team.run(task=question)
            findings = await write_findings(model_client, question, result.messages)
            extra = [findings] if findings else []
            return [loading, cleaning, featuring, *result.messages, *extra]
        finally:
            await model_client.close()


async def main():
    question = input("Ask a question about your data: ")
    messages = await run_question(question)

    for message in messages:
        print(f"[{message.source}]\n{message.content}")


if __name__ == "__main__":
    asyncio.run(main())