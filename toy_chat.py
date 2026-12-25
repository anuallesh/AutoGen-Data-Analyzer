import asyncio

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.conditions import MaxMessageTermination, TextMentionTermination
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.ui import Console

from llm import get_client


async def main() -> None:
    client = get_client()

    # Writer drafts one tagline and incorporates reviewer feedback.
    writer = AssistantAgent(
        "Writer",
        model_client=client,
        system_message=(
            "Write one short tagline for a data analysis project. "
            "Reply with the tagline only, and improve it if the Reviewer gives feedback."
        ),
    )

    # Reviewer approves a good tagline with the termination word or gives feedback.
    reviewer = AssistantAgent(
        "Reviewer",
        model_client=client,
        system_message=(
            "Review the tagline in two sentences. If it is clear and good, reply with "
            "the single word TERMINATE. Otherwise, say what to improve. Never write taglines yourself."
        ),
    )

    # Stop on the reviewer's approval or after eight messages.
    termination = TextMentionTermination("TERMINATE") | MaxMessageTermination(8)
    team = RoundRobinGroupChat([writer, reviewer], termination_condition=termination)

    try:
        await Console(
            team.run_stream(task="Tagline for an AI-powered multi-agent data analysis system")
        )
    except Exception as exc:
        message = str(exc).splitlines()[0].strip() if str(exc) else exc.__class__.__name__
        print(f"Provider error: {message}")
    finally:
        await client.close()


if __name__ == "__main__":
    asyncio.run(main())