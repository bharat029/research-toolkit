"""The research agent's answer, and the tool calls it came from."""

from typing import Any

from langchain.messages import AIMessage, AnyMessage
from pydantic import BaseModel, Field


class Source(BaseModel):
    """A tool call a research agent made: the tool's name and its arguments."""

    tool: str
    args: dict[str, Any]


class ResearchAgentResponse(BaseModel):
    """The answer to the user's question."""

    response: str = Field(
        description="The answer to the question above."
    )


def sources(messages: list[AnyMessage]) -> list[Source]:
    """Every tool call in a research agent's messages but read_tool_result's (it pages a call already listed): the sources
    of its report."""
    return [
        Source(tool=call["name"], args=call["args"])
        for m in messages
        if isinstance(m, AIMessage)
        for call in m.tool_calls
        if call["name"] != "read_tool_result"
    ]
