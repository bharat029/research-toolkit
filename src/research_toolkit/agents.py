from langchain.agents import create_agent
from langchain_llama_cpp import ChatLlama
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, Field
from research_toolkit.scratchpad import FolderScratchpad, LongResultMiddleware, Scratchpad
from research_toolkit.tools import (
    extract_page,
    list_daily_papers,
    list_models,
    list_papers,
    model_info,
    paper_info,
    web_search,
)


class ResearchAgentResponse(BaseModel):
    """Give the final answer and end the research. Call this only when the text your tools returned answers
    every part of the question. If any part is answered only partly, or the excerpts that cover it are cut off
    ("[...]"), keep researching first: search again, or read the page with extract_page.
    """

    response: str = Field(
        description="The final research response to the user query based on the listed sources only."
    )
    sources: list[str] = Field(description="List of sources used in the research.")


RESEARCH_AGENT_SYSTEM_PROMPT = """
<role>You are a research agent. Answer questions only from the sources your tools return, never from your own knowledge.</role>
<instructions>
<search>Be thorough in your search. For a multipart question ensure that you have enough information to answer all the questions before giving the final answer.</search>
<planning>Before your first tool call, break the question into small tasks that each need one or two tool calls, then do them one by one, checking each result before moving to the next.
<example>
Question: Which dense models under 10B from Mistral came out this year, and what context length does each support?
Tasks:
1. list_models(author="mistralai", num_parameters="max:10B", sort="created_at") to get the candidates.
2. Keep only those created this year that are original releases, not quants or finetunes.
3. model_info on each one left to read its context length.
4. Answer, citing each model's Hub page.
</example>
</planning>
<sources>Ensure to use the latest sources or official docs where ever possible.</sources>
<tool_use>Use all the tools you have fully if you feel that any key info you need to give a complete answer is missing.</tool_use>
<response>Keep the final response brief and to the point but don't forget to include citations.</response>
<citations>End every paragraph and list item of your answer with the URLs of the sources it came from, in square brackets, e.g. [https://example.com/page] or [https://a.com/x][https://b.org/y]. Cite only URLs that your tools returned, and only for what that page's text actually says. If the tools return nothing that answers the question, say so instead of answering.</citations>
</instructions>
"""


def create_research_agent(
    model: str = "groot-fan", thinking: bool = True, scratchpad: Scratchpad | None = None
) -> CompiledStateGraph:
    llm = ChatLlama(
        model=model,
        # temperature=1.25,
        # max_tokens=10_240,
        chat_template_kwargs={"enable_thinking": thinking},
    )
    # Same entry as the agent, so extraction doesn't swap models and lose the agent's prompt cache.
    extractor = ChatLlama(model=model, max_tokens=10_240, chat_template_kwargs={"enable_thinking": False})
    long_results = LongResultMiddleware(
        scratchpad=scratchpad or FolderScratchpad(),
        extractor=extractor,
        tool_names=["extract_page", "list_models", "list_papers", "list_daily_papers"],
    )

    return create_agent(
        model=llm,
        system_prompt=RESEARCH_AGENT_SYSTEM_PROMPT,
        response_format=ResearchAgentResponse,
        tools=[
            web_search,
            extract_page,
            list_models,
            model_info,
            list_papers,
            list_daily_papers,
            paper_info,
        ],
        middleware=[long_results],
        name="Research Agent",
    ).with_config(recursion_limit=20)
