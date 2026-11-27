from pathlib import Path

from langchain.agents import create_agent
from langchain_llama_cpp import ChatLlama
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, Field
from research_toolkit.memory import DEFAULT_FOLDER as DEFAULT_MEMORY_FOLDER
from research_toolkit.memory import MemoryMiddleware, create_memory_agent
from research_toolkit.prompts import load_prompt
from research_toolkit.scratchpad import (
    FolderScratchpad,
    LongResultMiddleware,
    Scratchpad,
)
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


RESEARCH_AGENT_SYSTEM_PROMPT = load_prompt("research_agent")


def create_research_agent(
    model: str = "groot-fan",
    thinking: bool = True,
    scratchpad: Scratchpad | None = None,
    memory_folder: Path = DEFAULT_MEMORY_FOLDER,
) -> CompiledStateGraph:
    llm = ChatLlama(
        model=model,
        # temperature=1.25,
        # max_tokens=10_240,
        chat_template_kwargs={"enable_thinking": thinking},
    )
    # Same entry as the agent, so extraction doesn't swap models and lose the agent's prompt cache.
    extractor = ChatLlama(
        model=model, max_tokens=10_240, chat_template_kwargs={"enable_thinking": False}
    )
    long_results = LongResultMiddleware(
        scratchpad=scratchpad or FolderScratchpad(),
        extractor=extractor,
        tool_names=["extract_page", "list_models", "list_papers", "list_daily_papers"],
    )
    # Same entry again, for the memory agent.
    memory_agent = create_memory_agent(
        # Thinking counts towards max_tokens.
        ChatLlama(model=model, max_tokens=10_240, chat_template_kwargs={"enable_thinking": True}),
        memory_folder,
    )
    memory = MemoryMiddleware(memory_agent, memory_folder)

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
        middleware=[long_results, memory],
        name="Research Agent",
        # 23 steps for the research, plus the memory subagent's two (before_agent, after_agent).
    ).with_config(recursion_limit=25)
