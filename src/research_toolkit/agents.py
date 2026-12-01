"""The research agent: a supervisor agent that keeps the memory, sends each question to one research subagent through
its research tool (a critic checks the subagent's report, round by round), and answers; then the research is saved.

    supervisor (recall, remember, forget, research: subagent <-> critic, up to 3 rounds) -> save
"""

import json
import operator
from datetime import date
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict, get_args
from uuid import uuid4

from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import after_agent, before_agent
from langchain.agents.middleware.types import OmitFromInput
from langchain.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    RemoveMessage,
    ToolMessage,
)
from langchain.tools import BaseTool, ToolRuntime, tool
from langchain_core.runnables import RunnableConfig
from langchain_llama_cpp import ChatLlama
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command
from pydantic import BaseModel, Field
from research_toolkit.passages import passage_finder
from research_toolkit.memory import DEFAULT_FOLDER as DEFAULT_MEMORY_FOLDER
from research_toolkit.memory import (
    Research,
    UserKind,
    memory_index,
    memory_tools,
    read_memories,
)
from research_toolkit.prompts import PromptName, load_prompt
from research_toolkit.response import ResearchAgentResponse, Source, sources
from research_toolkit.scratchpad import (
    FolderScratchpad,
    LongResultMiddleware,
    Scratchpad,
    read_page,
    thread_id,
)
from research_toolkit.tools import (
    extract_page,
    list_daily_papers,
    list_models,
    list_papers,
    model_info,
    paper_info,
    read_paper,
    web_search,
)

SUPERVISOR_STEPS = 25
# Every model call's cap on generated tokens, thinking included.
MAX_TOKENS = 32_768
# The id prefix of the memory index message put before each question.
MEMORY_INDEX_ID = "memory-index"
AGENT_STEPS = 25
# Rounds of critic feedback the subagent improves its report on; the verdict after the last one goes up as is.
FEEDBACK_ROUNDS = 3
# Passage-finder calls in flight at once, on groot-fan's free slots (slots 0-3 are pinned to the supervisor, research
# subagent, critic and saver).
FINDER_CONCURRENCY = 24
AgentName = Literal["web", "hub", "papers"]
# Each research subagent's system prompt and tools.
SUBAGENTS: dict[AgentName, tuple[PromptName, list[BaseTool]]] = {
    "web": ("web_agent", [web_search, extract_page]),
    "hub": ("hub_agent", [list_models, model_info]),
    "papers": (
        "papers_agent",
        [list_papers, paper_info, list_daily_papers, read_paper],
    ),
}
# The tools that can return results long enough to page.
LONG_RESULT_TOOLS = [
    t.name
    for t in [extract_page, list_models, list_papers, list_daily_papers, read_paper]
]


class Verdict(BaseModel):
    """Give your verdict on the report."""

    satisfied: bool = Field(description="As the verdict section says.")
    gaps: list[str] = Field(description="The gaps, as the verdict section says.")


class ResearchReport(BaseModel):
    """One report the research subagent gave the critic."""

    report: str


# The research subagent and the critic in turn: each report, then the critic's verdict on it.
Exchange = list[ResearchReport | Verdict]


class ResearchInput(TypedDict):
    """What the supervisor sends a research subagent."""

    agent: AgentName
    brief: str
    # The content of the memories the supervisor named, as the research agent gets them after the brief: research_history
    # memories as leads, memories about the user as memories. The critic sees neither.
    leads: str
    memories: str


class ResearchState(ResearchInput):
    """One question's research: what the subagent was sent, its conversation, and the critic's verdict. Each key
    past the input is set by a step before the steps that read it."""

    research_messages: list[AnyMessage]
    report: str
    gaps: list[str]
    rounds: int
    sources: list[Source]
    # Every report and verdict of this question's research, for inspection; each step adds its own.
    exchange: Annotated[Exchange, operator.add]


class SupervisorState(AgentState[ResearchAgentResponse]):
    """The supervisor agent's state: the chat, the current question, and its research, cleared when the question comes
    in and set by the research tool."""

    # The user's latest message, set when it comes in.
    question: Annotated[str, OmitFromInput]
    # The research, empty when the supervisor answered without it.
    report: Annotated[str, OmitFromInput]
    gaps: Annotated[list[str], OmitFromInput]
    sources: Annotated[list[Source], OmitFromInput]
    # The current question's research exchange, as the research subgraph ends it.
    exchange: Annotated[Exchange, OmitFromInput]


def _read_tool_output(outputs: dict[str, str], page_tokens: int) -> BaseTool:
    """The critic's tool: one page of a research tool call's full output."""

    @tool(parse_docstring=True, error_on_invalid_docstring=True)
    def read_tool_output(tool_call_id: str, page: int = 1) -> str:
        """Read one page of a research agent's tool call output.

        Args:
            tool_call_id: The call's id, as in tool_calls.
            page: The page to read, from 1.
        """
        if tool_call_id not in outputs:
            return f"No tool call has the id {tool_call_id!r}."
        return read_page(text=outputs[tool_call_id], page=page, page_tokens=page_tokens)

    return read_tool_output


def create_research_agent(
    model: str = "groot-fan",
    scratchpad: Scratchpad | None = None,
    memory_folder: Path = DEFAULT_MEMORY_FOLDER,
) -> CompiledStateGraph:
    # Every agent runs on the same entry, so nothing swaps models, each on a llama-server slot of its own: agents
    # sharing a slot take over each other's cache and re-prefill from zero. Thinking counts towards max_tokens.
    def llm(
        thinking: bool = True,
        slot: int | None = None,
    ) -> ChatLlama:
        return ChatLlama(
            model=model,
            max_tokens=MAX_TOKENS,
            chat_template_kwargs={"enable_thinking": thinking},
            id_slot=slot,
        )

    supervisor_llm = llm(slot=0)
    research_llm = llm(slot=1)
    critic_llm = llm(slot=2)
    saver_llm = llm(thinking=False, slot=3)
    # The extractor's calls run in parallel on whichever of groot-fan's 32 slots are free, without thinking.
    extractor = llm(thinking=False)
    scratchpad = scratchpad or FolderScratchpad()
    long_results = LongResultMiddleware(
        scratchpad=scratchpad,
        extractor=extractor,
        tool_names=LONG_RESULT_TOOLS,
    )
    today = date.today().isoformat()

    recall, remember, save_research, forget = memory_tools(folder=memory_folder)

    subagents = {
        name: create_agent(
            model=research_llm,
            tools=tools,
            system_prompt=load_prompt(name=prompt).format(today=today),
            middleware=[long_results],
            name=f"{name} agent",
        )
        for name, (prompt, tools) in SUBAGENTS.items()
    }
    critic_prompt = load_prompt(name="critic").format(today=today)

    saver = create_agent(
        model=saver_llm,
        tools=[save_research],
        system_prompt=load_prompt(name="research_save"),
        context_schema=Research,
        name="Research saver",
    )

    # --- The supervisor's hooks -------------------------------------------------------------------------------

    @before_agent(state_schema=SupervisorState)
    def clear_research(state: SupervisorState, runtime: Runtime) -> dict[str, Any]:
        """When a question comes in: keep it in state, and clear the last question's research, so it isn't taken for
        this one's."""
        return {
            "question": state["messages"][-1].text,
            "report": "",
            "gaps": [],
            "sources": [],
            "exchange": [],
        }

    @before_agent(state_schema=SupervisorState)
    def add_memory_index(state: SupervisorState, runtime: Runtime) -> dict[str, Any]:
        """When a question comes in: put the memory index, as it is now, just before the question, and take out the
        index given with an earlier question."""
        *history, question = state["messages"]
        index = HumanMessage(
            content=load_prompt(name="supervisor_index").format(
                index=memory_index(folder=memory_folder)
            ),
            id=f"{MEMORY_INDEX_ID}-{uuid4()}",
        )
        kept = [m for m in history if not (m.id or "").startswith(MEMORY_INDEX_ID)]
        # The chat is rebuilt in order: earlier turns, the index, then the question.
        return {
            "messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES), *kept, index, question]
        }

    @after_agent(state_schema=SupervisorState)
    def save(state: SupervisorState, runtime: Runtime) -> None:
        """After the answer: save the question, the report, its open gaps and sources as they are, under a name the
        saver picks. An answer given without research is not saved."""
        if not state["report"]:
            return None
        saved = Research(
            question=state["question"],
            report=state["report"],
            gaps=state["gaps"],
            sources=state["sources"],
        )
        task = HumanMessage(
            content=load_prompt(name="research_save_task").format(
                index=memory_index(folder=memory_folder),
                question=saved.question,
            )
        )
        saver.invoke(
            input={"messages": [task]},
            config={"recursion_limit": AGENT_STEPS},
            context=saved,
        )

    # --- The research: a subagent and the critic --------------------------------------------------------------

    def research(state: ResearchState) -> dict[str, Any]:
        """A subagent run: the brief, leads and memories first, then the critic's feedback added to its conversation each
        round."""
        first = "research_messages" not in state
        if first:
            history: list[AnyMessage] = []
            task = HumanMessage(
                content=load_prompt(name="research_brief").format(
                    brief=state["brief"],
                    leads=state["leads"],
                    memories=state["memories"],
                )
            )
        else:
            history = state["research_messages"]
            gaps = "\n".join(f"- {gap}" for gap in state["gaps"])
            task = HumanMessage(
                content=load_prompt(name="research_feedback").format(
                    gaps=gaps, brief=state["brief"]
                )
            )
        result = subagents[state["agent"]].invoke(
            input={"messages": [*history, task]},
            config={"recursion_limit": AGENT_STEPS},
        )
        report = result["messages"][-1].text
        update: dict[str, Any] = {
            "research_messages": result["messages"],
            "report": report,
            "sources": sources(messages=result["messages"]),
            "exchange": [ResearchReport(report=report)],
        }
        if first:
            # The critic counts its rounds from here.
            update["rounds"] = 0
        return update

    def critique(state: ResearchState, config: RunnableConfig) -> dict[str, Any]:
        """The critic checks the report against the brief and the subagent's tool calls."""
        messages = state["research_messages"]
        calls = [
            call for m in messages if isinstance(m, AIMessage) for call in m.tool_calls
        ]
        # A long result's full text is in the scratchpad; the subagent saw only its extracted passages.
        outputs = {
            m.tool_call_id: scratchpad.load(
                thread_id=thread_id(config=config), tool_call_id=m.tool_call_id
            )
            or m.text
            for m in messages
            if isinstance(m, ToolMessage)
        }
        critic = create_agent(
            model=critic_llm,
            tools=[
                _read_tool_output(
                    outputs=outputs,
                    page_tokens=long_results.page_tokens,
                ),
                passage_finder(
                    outputs=outputs,
                    finder=extractor,
                    page_tokens=long_results.page_tokens,
                    max_concurrency=FINDER_CONCURRENCY,
                ),
            ],
            system_prompt=critic_prompt,
            response_format=Verdict,
            name="Critic",
        )
        task = HumanMessage(
            content=load_prompt(name="critic_task").format(
                brief=state["brief"],
                report=state["report"],
                calls="\n".join(
                    f"{c['id']}: {c['name']}({json.dumps(obj=c['args'], ensure_ascii=False)})"
                    for c in calls
                ),
            )
        )
        verdict = Verdict.model_validate(
            obj=critic.invoke(
                input={"messages": [task]},
                config={"recursion_limit": AGENT_STEPS},
            )["structured_response"]
        )
        return {
            "gaps": [] if verdict.satisfied else verdict.gaps,
            "rounds": state["rounds"] + 1,
            "exchange": [verdict],
        }

    def after_critique(state: ResearchState) -> str:
        if not state["gaps"] or state["rounds"] > FEEDBACK_ROUNDS:
            return END
        return "research"

    research_graph = StateGraph(state_schema=ResearchState, input_schema=ResearchInput)
    research_graph.add_node(node=research)
    research_graph.add_node(node=critique)
    research_graph.add_edge(start_key=START, end_key="research")
    research_graph.add_edge(start_key="research", end_key="critique")
    research_graph.add_conditional_edges(
        source="critique",
        path=after_critique,
        path_map=["research", END],
    )

    researcher = research_graph.compile(name="Research")

    # --- The supervisor ---------------------------------------------------------------------------------------

    @tool(
        name_or_callable="research",
        parse_docstring=True,
        error_on_invalid_docstring=True,
    )
    def research_tool(
        agent: AgentName, brief: str, memories: list[str], runtime: ToolRuntime
    ) -> Command:
        """Send the question to one research agent with its brief and the memories you name.

        Returns the reviewed report and any gaps still open.

        Args:
            agent: The research agent, as the research section lists them.
            brief: The brief, as the brief section says.
            memories: The names of the memories to send with the brief, as in the index and the brief section says.
        """
        # The named memories' content goes to the research agent as saved, split by kind; none of the chat with the user
        # goes to the research.
        result = researcher.invoke(
            input={
                "agent": agent,
                "brief": brief,
                "leads": read_memories(
                    folder=memory_folder, names=memories, kinds={"research_history"}
                ),
                "memories": read_memories(
                    folder=memory_folder, names=memories, kinds=set(get_args(UserKind))
                ),
            },
            config={**runtime.config, "recursion_limit": AGENT_STEPS},
        )
        gaps = "\n".join(f"- {gap}" for gap in result["gaps"]) or "None."
        reply = f"<report>\n{result['report']}\n</report>\n\n<open_gaps>\n{gaps}\n</open_gaps>"
        return Command(
            update={
                "report": result["report"],
                "gaps": result["gaps"],
                "sources": result["sources"],
                "exchange": result["exchange"],
                "messages": [
                    ToolMessage(
                        content=reply,
                        tool_call_id=runtime.tool_call_id,
                        name="research",
                    )
                ],
            }
        )

    supervisor = create_agent(
        model=supervisor_llm,
        tools=[recall, remember, forget, research_tool],
        system_prompt=load_prompt(name="supervisor").format(today=today),
        middleware=[clear_research, add_memory_index, save],
        response_format=ResearchAgentResponse,
        state_schema=SupervisorState,
        name="Research Agent",
    )
    return supervisor.with_config(recursion_limit=SUPERVISOR_STEPS)
