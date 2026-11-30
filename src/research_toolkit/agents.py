"""The research agent: a supervisor that keeps the memory and routes each question to one research subagent, whose
report a critic checks, round by round, before the supervisor answers.

    memory -> route -> research (subagent <-> critic, up to 3 rounds) -> answer -> save
"""

import json
import operator
from datetime import date
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict

from langchain.agents import create_agent
from langchain.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain.tools import BaseTool, tool
from langchain_core.runnables import RunnableConfig
from langchain_llama_cpp import ChatLlama
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field
from research_toolkit.passages import passage_finder
from research_toolkit.memory import DEFAULT_FOLDER as DEFAULT_MEMORY_FOLDER
from research_toolkit.memory import Answer, memory_index, memory_tools, read_memories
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

SUPERVISOR_STEPS = 10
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
LONG_RESULT_TOOLS = [t.name for t in [extract_page, list_models, list_papers, list_daily_papers, read_paper]]


class Route(BaseModel):
    """Send the user's question to one research agent."""

    agent: AgentName = Field(
        description="The research agent you chose."
    )
    brief: str = Field(
        description="The question in full, its parts, and what memory gives for it, as the brief section says."
    )


class Memory(BaseModel):
    """Give the memories that bear on the question."""

    names: list[str] = Field(
        description="The names of the memories that bear on the question, as in the index; empty if none."
    )


class Verdict(BaseModel):
    """Give your verdict on the report."""

    satisfied: bool = Field(description="As the verdict section says.")
    gaps: list[str] = Field(
        description="The gaps, as the verdict section says."
    )


class ResearchReport(BaseModel):
    """One report the research subagent gave the critic."""

    report: str


# The research subagent and the critic in turn: each report, then the critic's verdict on it.
Exchange = list[ResearchReport | Verdict]


class ResearchInput(TypedDict):
    """What the supervisor sends a research subagent."""

    agent: AgentName
    brief: str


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


class SupervisorInput(TypedDict):
    """The chat with the user."""

    messages: Annotated[list[AnyMessage], add_messages]


class SupervisorState(SupervisorInput):
    """The chat with the user, and the supervisor's work on the current question. Each key past the input is set by a
    step before the steps that read it."""

    # The user's latest message, set by the memory step.
    question: str
    # The memories the memory step named for the question, in full, for the route and answer steps.
    memory: str
    route: Route
    report: str
    gaps: list[str]
    sources: list[Source]
    # The current question's research exchange, as the research subgraph ends it.
    exchange: Exchange
    structured_response: ResearchAgentResponse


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
        max_tokens: int = 10_240, thinking: bool = True, slot: int | None = None
    ) -> ChatLlama:
        return ChatLlama(
            model=model,
            max_tokens=max_tokens,
            chat_template_kwargs={"enable_thinking": thinking},
            id_slot=slot,
        )

    supervisor_llm = llm(slot=0)
    research_llm = llm(slot=1)
    # The critic thinks through every claim and its passage before its verdict.
    critic_llm = llm(max_tokens=32_768, slot=2)
    saver_llm = llm(slot=3)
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
    supervisor_prompt = load_prompt(name="supervisor").format(today=today)
    memory_agent = create_agent(
        model=supervisor_llm,
        tools=[recall, remember, forget],
        system_prompt=supervisor_prompt,
        response_format=Memory,
        name="Supervisor",
    )
    router = supervisor_llm.with_structured_output(schema=Route)
    answerer = supervisor_llm.with_structured_output(schema=ResearchAgentResponse)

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
        context_schema=Answer,
        name="Research saver",
    )

    # --- The supervisor ---------------------------------------------------------------------------------------

    def memory(state: SupervisorState) -> dict[str, Any]:
        """Step 1: the supervisor picks the memories the question needs and updates the memories about the user."""
        # The user's latest message is the question this run answers.
        question = [m for m in state["messages"] if isinstance(m, HumanMessage)][-1].text
        task = HumanMessage(
            content=load_prompt(name="supervisor_memory").format(
                index=memory_index(folder=memory_folder),
                question=question,
            )
        )
        result = memory_agent.invoke(
            input={"messages": [*state["messages"], task]},
            config={"recursion_limit": SUPERVISOR_STEPS},
        )
        names = Memory.model_validate(obj=result["structured_response"]).names
        return {
            "question": question,
            "memory": read_memories(folder=memory_folder, names=names),
        }

    def route(state: SupervisorState) -> dict[str, Any]:
        """Step 2: the supervisor picks one research agent and writes its brief."""
        task = HumanMessage(
            content=load_prompt(name="supervisor_route").format(
                question=state["question"],
                memory=state["memory"],
            )
        )
        return {
            "route": router.invoke(
                input=[
                    SystemMessage(content=supervisor_prompt),
                    *state["messages"],
                    task,
                ]
            )
        }

    def send_research(state: SupervisorState) -> Send:
        # Only the agent and the brief go to the research: none of the chat with the user.
        return Send(
            node="research",
            arg={"agent": state["route"].agent, "brief": state["route"].brief},
        )

    def answer(state: SupervisorState) -> dict[str, Any]:
        """Step 3: the supervisor answers the user from the reviewed report, naming any gaps still open."""
        gaps = "\n".join(f"- {gap}" for gap in state["gaps"]) or "None."
        task = HumanMessage(
            content=load_prompt(name="supervisor_answer").format(
                question=state["question"],
                memory=state["memory"],
                report=state["report"],
                gaps=gaps,
            )
        )
        # with_structured_output is typed as returning any model or a dict; this one returns a ResearchAgentResponse.
        response = ResearchAgentResponse.model_validate(
            obj=answerer.invoke(
                input=[
                    SystemMessage(content=supervisor_prompt),
                    *state["messages"],
                    task,
                ]
            )
        )
        return {
            "structured_response": response,
            "messages": [AIMessage(content=response.response)],
        }

    def save(state: SupervisorState) -> dict[str, Any]:
        """After the answer: save the question, answer and sources as they are, under a name the saver picks."""
        saved = Answer(
            question=state["question"],
            response=state["structured_response"].response,
            sources=state["sources"],
        )
        task = HumanMessage(
            content=load_prompt(name="research_save_task").format(
                index=memory_index(folder=memory_folder),
                question=saved.question,
                answer=saved.response,
            )
        )
        saver.invoke(
            input={"messages": [task]},
            config={"recursion_limit": AGENT_STEPS},
            context=saved,
        )
        return {}

    # --- The research: a subagent and the critic --------------------------------------------------------------

    def research(state: ResearchState) -> dict[str, Any]:
        """A subagent run: the brief first, then the critic's feedback added to its conversation each round."""
        first = "research_messages" not in state
        if first:
            history: list[AnyMessage] = []
            task = HumanMessage(content=state["brief"])
        else:
            history = state["research_messages"]
            gaps = "\n".join(f"- {gap}" for gap in state["gaps"])
            task = HumanMessage(
                content=load_prompt(name="research_feedback").format(gaps=gaps, brief=state["brief"])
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
                _read_tool_output(outputs=outputs, page_tokens=long_results.page_tokens),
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

    graph = StateGraph(state_schema=SupervisorState, input_schema=SupervisorInput)
    graph.add_node(node=memory)
    graph.add_node(node=route)
    graph.add_node(node="research", action=research_graph.compile())
    graph.add_node(node=answer)
    graph.add_node(node=save)
    graph.add_edge(start_key=START, end_key="memory")
    graph.add_edge(start_key="memory", end_key="route")
    graph.add_conditional_edges(
        source="route",
        path=send_research,
        path_map=["research"],
    )
    graph.add_edge(start_key="research", end_key="answer")
    graph.add_edge(start_key="answer", end_key="save")
    graph.add_edge(start_key="save", end_key=END)
    return graph.compile(name="Research Agent")
