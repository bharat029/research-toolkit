"""The research agent's final response, and the tool calls its answer came from."""

from typing import Any

from langchain.messages import AIMessage, AnyMessage, HumanMessage
from pydantic import BaseModel, Field


class Source(BaseModel):
    """A tool call the agent made: the tool's name and its arguments."""

    tool: str
    args: dict[str, Any]


class ResearchAgentResponse(BaseModel):
    """Give the final answer. Call this only once you have fully answered the user's question."""

    response: str = Field(
        description="The answer to the question, from your tool results only, with no citations in the text."
    )


def sources(messages: list[AnyMessage]) -> list[Source]:
    """Every tool call the agent made since the last question: the sources of its answer."""
    question = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
    return [
        Source(tool=call["name"], args=call["args"])
        for m in messages[question:]
        if isinstance(m, AIMessage)
        for call in m.tool_calls
        if call["name"] != ResearchAgentResponse.__name__
    ]
