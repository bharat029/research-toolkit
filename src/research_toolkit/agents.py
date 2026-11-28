from datetime import date
from pathlib import Path

from langchain.agents import create_agent
from langchain_llama_cpp import ChatLlama
from langgraph.graph.state import CompiledStateGraph
from research_toolkit.memory import DEFAULT_FOLDER as DEFAULT_MEMORY_FOLDER
from research_toolkit.memory import MemoryMiddleware, create_memory_agent
from research_toolkit.prompts import load_prompt
from research_toolkit.response import ResearchAgentResponse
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
        model=model,
        max_tokens=10_240,
        chat_template_kwargs={"enable_thinking": False},
    )
    long_results = LongResultMiddleware(
        scratchpad=scratchpad or FolderScratchpad(),
        extractor=extractor,
        tool_names=["extract_page", "list_models", "list_papers", "list_daily_papers"],
    )
    # Same entry again, for the memory agent.
    memory_agent = create_memory_agent(
        # Thinking counts towards max_tokens.
        ChatLlama(
            model=model,
            max_tokens=10_240,
            chat_template_kwargs={"enable_thinking": True},
        ),
        memory_folder,
    )
    memory = MemoryMiddleware(memory_agent, memory_folder)

    return create_agent(
        model=llm,
        system_prompt=load_prompt("research_agent").format(
            today=date.today().isoformat()
        ),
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
        # 23 steps for the research, plus MemoryMiddleware's before_agent and after_agent nodes.
    ).with_config(recursion_limit=25)
