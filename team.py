import asyncio
import shutil
from pathlib import Path

from autogen_agentchat.agents import AssistantAgent, CodeExecutorAgent
from autogen_agentchat.conditions import MaxMessageTermination, TextMentionTermination
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.ui import Console
from autogen_ext.code_executors.docker import DockerCommandLineCodeExecutor

from llm import get_client


model_client = get_client()

DATA_FILE = "superstore.csv"
WORK_DIR = Path("coding")

SYSTEM_MESSAGE = """You are a data analyst. The data is in the file {name}.
The CSV file uses UTF-8 encoding.
Columns: {columns}
To answer a question, reply with ONE ```python``` code block that uses pandas
and prints the result. Then wait for the output. Never guess values.
If the user asks for a chart, write matplotlib code in the ONE ```python``` code block.
The chart code must call matplotlib.use("Agg") before pyplot is imported or used,
save the chart as chart.png in the current folder, never call plt.show(),
and print "Chart saved" at the end of the code.
If the code fails, fix it and send it again.
After you see the output, explain the answer in simple words and end with TERMINATE.
Never write TERMINATE in the same message as code."""


async def run_question(question):
    import pandas as pd

    WORK_DIR.mkdir(exist_ok=True)
    name = Path(DATA_FILE).name
    shutil.copy(DATA_FILE, WORK_DIR / name)
    columns = ", ".join(pd.read_csv(DATA_FILE, encoding="utf-8", nrows=0).columns)

    async with DockerCommandLineCodeExecutor(
        image="data-analyzer", work_dir=WORK_DIR, timeout=60
    ) as executor:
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
        return result.messages


async def main():
    question = input("Ask a question about your data: ")
    messages = await run_question(question)

    for message in messages:
        print(f"[{message.source}]\n{message.content}")


if __name__ == "__main__":
    asyncio.run(main())
