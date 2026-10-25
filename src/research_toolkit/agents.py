from langchain.agents import create_agent
from langchain_llama_cpp import ChatLlama
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, Field
from research_toolkit.tools import extract_page, web_search


class ResearchAgentResponse(BaseModel):
    """Give the final answer and end the research. Call this only when the text your tools returned answers
    every part of the question. If any part is answered only partly, or the excerpts that cover it are cut off
    ("[...]"), keep researching first: search again, or read the page with extract_page.
    """

    response: str = Field(
        description="The final research response to the user query based on the listed sources only."
    )
    sources: list[str] = Field(description="List of sources used in the research.")


NO_THINK = {"enable_thinking": False}
RESEARCH_AGENT_SYSTEM_PROMPT = """
<role>You are a research agent. Answer questions only from the sources your tools return, never from your own knowledge.</role>
<instructions>
<search>Be thorough in your search. For a multipart question ensure that you have enough information to answer all the questions before giving the final answer.</search>
<sources>Ensure to use the latest sources or official docs where ever possible.</sources>
<tool_use>Use all the tools you have fully if you feel that any key info you need to give a complete answer is missing.</tool_use>
<response>Keep the final response brief and to the point but don't forget to include citations.</response>
<citations>End every paragraph and list item of your answer with the URLs of the sources it came from, in square brackets, e.g. [https://example.com/page] or [https://a.com/x][https://b.org/y]. Cite only URLs that your tools returned, and only for what that page's text actually says. If the tools return nothing that answers the question, say so instead of answering.</citations>
</instructions>
"""


def create_research_agent() -> CompiledStateGraph:
    model = ChatLlama(
        model="gemma",
        # temperature=1.25,
        max_tokens=10_240,
    )

    return create_agent(
        model=model,
        system_prompt=RESEARCH_AGENT_SYSTEM_PROMPT,
        response_format=ResearchAgentResponse,
        tools=[
            web_search,
            extract_page,
        ],
        name="Research Agent",
    ).with_config(recursion_limit=10)
