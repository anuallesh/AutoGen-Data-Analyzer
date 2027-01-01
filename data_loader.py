"""DataLoader agent: reads a CSV, Excel or PDF file and saves it as data.csv."""
from pathlib import Path

import pandas as pd
from autogen_agentchat.agents import BaseChatAgent
from autogen_agentchat.base import Response
from autogen_agentchat.messages import TextMessage

from pdf_loader import load_pdf


def load_file(path):
    """Read a CSV, Excel or PDF file into a DataFrame."""
    suffix = Path(path).suffix.lower()
    if suffix == ".pdf":
        return load_pdf(path)
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(path)
    try:
        return pd.read_csv(path, encoding="utf-8")
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin-1")


class DataLoaderAgent(BaseChatAgent):
    """An agent with fixed rules, so it makes no Gemini call."""

    def __init__(self, source, target):
        super().__init__("DataLoader", "Loads the uploaded file")
        self.source = Path(source)
        self.target = Path(target)

    @property
    def produced_message_types(self):
        return (TextMessage,)

    async def on_messages(self, messages, cancellation_token):
        data = load_file(self.source)
        data.to_csv(self.target, index=False, encoding="utf-8")
        kind = self.source.suffix.lstrip(".").upper()
        report = (
            "Loading report\n"
            f"- File type: {kind}\n"
            f"- Rows: {len(data)}, columns: {data.shape[1]}\n"
            f"- Columns: {', '.join(data.columns.astype(str))}"
        )
        return Response(chat_message=TextMessage(content=report, source=self.name))

    async def on_reset(self, cancellation_token):
        pass

    