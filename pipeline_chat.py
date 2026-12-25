import asyncio
import re
from pathlib import Path

import pandas as pd

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.conditions import MaxMessageTermination, TextMentionTermination
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.ui import Console

from cleaner import clean
from llm import get_client
from loader import load_csv, summarize


CSV_PATH = "superstore.csv"


async def main() -> None:
    project_dir = Path(__file__).resolve().parent

    df = load_csv(project_dir / CSV_PATH)
    print("Columns:", list(df.columns))
    print("Row count:", len(df))
    df, report = clean(df)
    df.to_csv(project_dir / "cleaned.csv", index=False)
    print(f"Cleaning report: {report}")

    question = input("Question: ")

    client = None
    try:
        client = get_client()

        data_loader = AssistantAgent(
            "DataLoader",
            model_client=client,
            system_message=(
                "Present the data summary in at most 4 short lines: rows, columns, and types. "
                "Pass the summary to DataCleaner. Do not write code. "
                "Never answer the user's question, never name any product or result, and never guess. "
                "Only describe the structure of the data."
            ),
        )

        data_cleaner = AssistantAgent(
            "DataCleaner",
            model_client=client,
            system_message=(
                "Explain in at most 3 short lines what the cleaning report changed. "
                "Pass your explanation to DataAnalyzer. Do not write code. "
                "Only describe what the cleaning report changed. Do not mention the question or any result."
            ),
        )

        data_analyzer = AssistantAgent(
            "DataAnalyzer",
            model_client=client,
            system_message=(
                "A pandas DataFrame named df is already loaded and cleaned. Write pandas code "
                "in ONE ```python block that prints the answer to the question; do not load "
                "files; do not explain; end the reply with the word TERMINATE. "
                "Put the word TERMINATE after the closing code fence on its own line, never inside the code block. "
                "If the question needs a column that does not exist in the data summary, print a one-line "
                "message naming the missing column instead of guessing."
            ),
        )

        termination = TextMentionTermination("TERMINATE") | MaxMessageTermination(6)
        team = RoundRobinGroupChat(
            [data_loader, data_cleaner, data_analyzer],
            termination_condition=termination,
        )

        task = (
            f"Data summary:\n{summarize(df)}\n\n"
            f"Cleaning report:\n{report}\n\n"
            f"Question:\n{question}"
        )

        result = await Console(team.run_stream(task=task))

        analyzer_message = next(
            (
                message.content
                for message in reversed(result.messages)
                if message.source == "DataAnalyzer"
            ),
            "",
        )

        match = re.search(r"```python\s*(.*?)```", analyzer_message, re.DOTALL | re.IGNORECASE)
        code = match.group(1).strip() if match else ""
        code = re.sub(r"\bTERMINATE\b", "", code).strip()

        print("Python code:")
        print(code)

        if code:
            # This exec will be replaced by the Docker executor in Week 2.
            exec(code, {"df": df, "pd": pd})
    except Exception as exc:
        message = str(exc).splitlines()[0].strip() if str(exc) else exc.__class__.__name__
        print(f"Provider error: {message}")
    finally:
        if client is not None:
            await client.close()


if __name__ == "__main__":
    asyncio.run(main())
