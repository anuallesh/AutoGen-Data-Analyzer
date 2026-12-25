import asyncio
import os

from dotenv import load_dotenv
from autogen_agentchat.agents import AssistantAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient


MODEL = "gemini-3.8-flash"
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

agent = AssistantAgent("helper", model_client=client)


async def main():
    try:
        result = await agent.run(task="Say hello in one line")
        print(result.messages[-1].content)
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