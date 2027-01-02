"""LEGACY first-week script, not used by the app (run app.py or team.py).

It runs AI-written code with exec() on your own computer, without Docker.
"""
import asyncio
import os
import re

import pandas as pd
from dotenv import load_dotenv
from autogen_agentchat.agents import AssistantAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient

from llm import MODEL
from loader import load_csv, summarize
from cleaner import clean


GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

project_dir = os.path.dirname(os.path.abspath(__file__))
env_path = os.path.join(project_dir, ".env")

if not os.path.isfile(env_path):
    print(f"Error: The required .env file was not found at {env_path}")
    raise SystemExit(1)

load_dotenv(dotenv_path=env_path)

api_key = os.getenv("GEMINI_API_KEY")
if not api_key or not api_key.strip():
    print("Error: GEMINI_API_KEY is missing or empty in the .env file.")
    raise SystemExit(1)

client = OpenAIChatCompletionClient(
    model=MODEL,
    base_url=GEMINI_BASE_URL,
    api_key=api_key,
    model_info={
        "vision": False,
        "function_calling": False,
        "json_output": False,
        "structured_output": False,
        "family": "unknown",
    },
)

system_message = (
    "A pandas DataFrame named df is already loaded and cleaned. "
    "Given a data summary and a question, write pandas code in ONE ```python block that prints the answer; "
    "do not load files; do not explain."
)
agent = AssistantAgent("DataAnalyzer", model_client=client, system_message=system_message)


async def main():
    try:
        sales_path = os.path.join(project_dir, "sales.csv")
        df = load_csv(sales_path)
        df, report = clean(df)
        print("Cleaning report:", report)

        question = input("Ask a question about the sales data: ")
        data_summary = summarize(df)
        prompt = f"Data summary:\n{data_summary}\n\nQuestion:\n{question}"

        result = await agent.run(task=prompt)
        reply = result.messages[-1].content

        match = re.search(r"```python\s*(.*?)```", reply, re.DOTALL | re.IGNORECASE)
        if match:
            code = match.group(1).strip()
            print("Generated code:")
            print(code)
            # This exec will be replaced by the Docker executor later.
            exec(code, {"df": df, "pd": pd})
            print("Answer printed above.")
        else:
            print(reply)
    except Exception as exc:
        print("API error:")
        print(str(exc))

        body = getattr(exc, "body", None)
        if body:
            print("Provider response:", body)

        response = getattr(exc, "response", None)
        if response is not None:
            try:
                print("Provider response text:", response.text)
            except Exception:
                pass
    finally:
        await client.close()


asyncio.run(main())
