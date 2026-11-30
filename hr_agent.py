
import os
import asyncio

from dotenv import load_dotenv
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.ui import Console
from autogen_ext.models.openai import OpenAIChatCompletionClient


# Load environment variables from .env
load_dotenv()

# Read OpenAI API key
api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    raise ValueError(
        "OPENAI_API_KEY is missing. Please add it to your .env file."
    )


# Create OpenAI model client
model_client = OpenAIChatCompletionClient(
    model="gpt-4o-mini",
    api_key=api_key
)


# Create HR Assistant Agent
agent = AssistantAgent(
    name="hr_assistant",
    model_client=model_client,
    system_message="You are an HR assistant."
)


# Main asynchronous function
async def main():

    try:
        print("\nStarting AutoGen HR Assistant...\n")

        # Ask the agent to generate a job description
        await Console(
            agent.run_stream(
                task=(
                    "Write exactly five numbered lines for a "
                    "Junior Python Developer job description. "
                    "Do not include an introduction or conclusion."
                )
            )
        )

    finally:
        # Close the model client
        await model_client.close()


# Run the asynchronous program
if __name__ == "__main__":
    asyncio.run(main())
