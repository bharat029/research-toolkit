from datetime import date
from pathlib import Path
from typing import Any

from langchain.messages import AIMessage, HumanMessage, ToolMessage
from langchain.tools import ToolRuntime
from langgraph.graph.message import add_messages

from research_toolkit.memory import (
    MEMORY_MESSAGE,
    Answer,
    MemoryMiddleware,
    memory_index,
    memory_tools,
)
from research_toolkit.response import ResearchAgentResponse, Source


class FakeMemoryAgent:
    """Stands in for the memory agent: records the tasks and contexts it gets, replies with a fixed text."""

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.tasks: list[str] = []
        self.contexts: list[Answer | None] = []

    def invoke(self, input: dict[str, Any], context: Answer | None = None) -> dict[str, Any]:
        self.tasks.append(input["messages"][0].text)
        self.contexts.append(context)
        return {"messages": [*input["messages"], AIMessage(self.reply)]}


def remember(folder: Path, name: str, kind: str, description: str, content: str) -> str:
    recall, remember, save_research, forget = memory_tools(folder)
    return remember.invoke({"name": name, "kind": kind, "description": description, "content": content})


def save_research(folder: Path, name: str, description: str, answer: Answer | None) -> str:
    recall, remember, save_research, forget = memory_tools(folder)
    runtime = ToolRuntime(state={}, context=answer, config={}, stream_writer=None, tool_call_id="1", store=None)
    return save_research.invoke({"name": name, "description": description, "runtime": runtime})


QWEN = Answer(
    question="Which quants fit under 20 GB?",
    response="UD-Q3_K_M is 16.6 GB.",
    sources=[Source(tool="model_info", args={"repo_id": "unsloth/Qwen3.6-35B-A3B-GGUF"})],
)


# --- Tools --------------------------------------------------------------------------------------------------------


def test_remember_writes_a_markdown_file_with_frontmatter(tmp_path: Path) -> None:
    assert remember(tmp_path, "user-hardware", "hardware", "The user's\nmachine", "Mac mini, 24 GB.") == (
        "Remembered 'user-hardware'."
    )
    assert (tmp_path / "user-hardware.md").read_text(encoding="utf-8") == (
        f"---\ndescription: The user's machine\nkind: hardware\nsaved: {date.today()}\n---\n\nMac mini, 24 GB.\n"
    )


def test_recall_and_forget(tmp_path: Path) -> None:
    recall, _, _, forget = memory_tools(tmp_path)
    remember(tmp_path, "user-hardware", "hardware", "d", "Mac mini.")
    assert recall.invoke({"name": "user-hardware"}).endswith("Mac mini.\n")
    assert forget.invoke({"name": "user-hardware"}) == "Forgot 'user-hardware'."
    assert recall.invoke({"name": "user-hardware"}) == "No memory is named 'user-hardware'."


def test_a_name_cannot_reach_outside_the_folder(tmp_path: Path) -> None:
    folder = tmp_path / "memory"
    assert remember(folder, "../Outside", "hardware", "d", "c") == "Remembered 'outside'."
    assert (folder / "outside.md").exists()
    assert not (tmp_path / "Outside.md").exists()


def test_save_research_saves_the_question_answer_and_sources_as_they_are(tmp_path: Path) -> None:
    assert save_research(tmp_path, "qwen-quants", "Qwen quants under 20 GB", QWEN) == "Saved 'qwen-quants'."
    assert (tmp_path / "qwen-quants.md").read_text(encoding="utf-8") == (
        f"---\ndescription: Qwen quants under 20 GB\nkind: research_history\nsaved: {date.today()}\n---\n\n"
        "## Question\n\nWhich quants fit under 20 GB?\n\n## Answer\n\nUD-Q3_K_M is 16.6 GB.\n\n"
        '## Sources\n\n- model_info({"repo_id": "unsloth/Qwen3.6-35B-A3B-GGUF"})\n'
    )


def test_save_research_with_an_older_note_s_name_replaces_it(tmp_path: Path) -> None:
    save_research(tmp_path, "qwen-quants", "Last month", QWEN)
    newer = Answer(QWEN.question, "UD-Q3_K_M is 16.4 GB.", QWEN.sources)
    save_research(tmp_path, "qwen-quants", "Today", newer)
    assert [p.name for p in tmp_path.glob("*.md")] == ["qwen-quants.md"]
    assert "16.4 GB" in (tmp_path / "qwen-quants.md").read_text(encoding="utf-8")


def test_save_research_before_an_answer_saves_nothing(tmp_path: Path) -> None:
    assert save_research(tmp_path, "qwen-quants", "d", None) == "There is no answer to save yet."
    assert not list(tmp_path.glob("*.md"))


def test_the_index_is_one_line_per_memory_by_name(tmp_path: Path) -> None:
    remember(tmp_path, "b-style", "answer_preferences", "How answers are written", "x")
    remember(tmp_path, "a-hardware", "hardware", "The user's machine", "y")
    assert memory_index(tmp_path) == (
        f"a-hardware [hardware] (saved {date.today()}): The user's machine\n"
        f"b-style [answer_preferences] (saved {date.today()}): How answers are written"
    )
    assert memory_index(tmp_path / "missing") == "No memories yet."


# --- Middleware ---------------------------------------------------------------------------------------------------


def test_the_memory_agent_reply_goes_just_before_the_question(tmp_path: Path) -> None:
    remember(tmp_path, "user-hardware", "hardware", "The user's machine", "Mac mini.")
    agent = FakeMemoryAgent("The user has a Mac mini.")
    state = {"messages": add_messages([], [HumanMessage("earlier"), HumanMessage("Which quants fit?")])}
    update = MemoryMiddleware(agent, tmp_path).before_agent(state, None)
    assert agent.tasks[0].startswith(
        f"<index>\nuser-hardware [hardware] (saved {date.today()}): The user's machine\n</index>\n\n"
        "<question>\nWhich quants fit?\n</question>\n\n<task>"
    )
    messages = add_messages(state["messages"], update["messages"])
    assert [(m.name, m.text) for m in messages] == [
        (None, "earlier"),
        (MEMORY_MESSAGE, "<memory>\nThe user has a Mac mini.\n</memory>"),
        (None, "Which quants fit?"),
    ]


def test_after_the_answer_the_memory_agent_reads_the_conversation_without_the_memory(tmp_path: Path) -> None:
    remember(tmp_path, "user-hardware", "hardware", "The user's machine", "Mac mini.")
    agent = FakeMemoryAgent("Done.")
    messages = [
        HumanMessage("<memory>\nThe user has a Mac mini.\n</memory>", name=MEMORY_MESSAGE),
        HumanMessage("Too long."),
        AIMessage("Shorter then."),
    ]
    MemoryMiddleware(agent, tmp_path).after_agent({"messages": messages}, None)
    assert agent.tasks[0].startswith(
        f"<index>\nuser-hardware [hardware] (saved {date.today()}): The user's machine\n</index>\n\n"
        "<conversation>\nUser: Too long.\nAssistant: Shorter then.\n</conversation>\n\n<task>"
    )
    # No structured response: there is no answer for save_research.
    assert agent.contexts == [None]


def test_after_the_answer_save_research_gets_the_question_answer_and_sources(tmp_path: Path) -> None:
    agent = FakeMemoryAgent("Done.")
    messages = [
        HumanMessage("<memory>\nNothing relevant.\n</memory>", name=MEMORY_MESSAGE),
        HumanMessage(QWEN.question),
        AIMessage("", tool_calls=[{"name": "model_info", "args": QWEN.sources[0].args, "id": "1"}]),
        ToolMessage("files", tool_call_id="1"),
        AIMessage("", tool_calls=[{"name": "ResearchAgentResponse", "args": {"response": QWEN.response}, "id": "2"}]),
    ]
    state = {"messages": messages, "structured_response": ResearchAgentResponse(response=QWEN.response)}
    MemoryMiddleware(agent, tmp_path).after_agent(state, None)
    assert agent.contexts == [QWEN]
