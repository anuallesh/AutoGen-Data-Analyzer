import os
from pathlib import Path

from dotenv import load_dotenv
from autogen_ext.models.openai import OpenAIChatCompletionClient


MODEL = "gemini-flash-lite-latest"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

load_dotenv(dotenv_path=Path(__file__).resolve().with_name(".env"))


def get_client() -> OpenAIChatCompletionClient:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or not api_key.strip():
        raise ValueError("GEMINI_API_KEY is missing or empty in the .env file.")

    return OpenAIChatCompletionClient(
        model=MODEL,
        base_url=GEMINI_BASE_URL,
        api_key=api_key.strip(),
        max_retries=6,
        timeout=120,
        model_info={
            "vision": False,
            "function_calling": False,
            "json_output": False,
            "structured_output": False,
            "family": "unknown",
        },
    )