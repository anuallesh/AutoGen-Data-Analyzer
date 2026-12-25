import os, httpx
from dotenv import load_dotenv
from llm import MODEL

load_dotenv()

for i in range(2):
    r = httpx.post(
        "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        headers={"Authorization": f"Bearer {os.getenv('GEMINI_API_KEY')}"},
        json={"model": MODEL, "messages": [{"role": "user", "content": "Say hi"}]},
        timeout=60,
    )
    print(i + 1, MODEL, r.status_code, r.text[:800])