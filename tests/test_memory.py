from datetime import date
from pathlib import Path
from typing import Any

from langchain.messages import AIMessage, HumanMessage
from langgraph.graph.message import add_messages

from research_toolkit.memory import MEMORY_MESSAGE, MemoryMiddleware, memory_index, memory_tools


class FakeMemoryAgent:
    """Stands in for the memory agent: records the tasks it gets, replies with a fixed text."""

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.tasks: list[str] = []

    def invoke(self, input: dict[str, Any]) -> dict[str, Any]:
        self.tasks.append(input["messages"][0].text)
        return {"messages": [*input["messages"], AIMessage(self.reply)]}


def remember(folder: Path, name: str, kind: str, description: str, content: str) -> str:
    recall, remember, forget = memory_tools(folder)
    return remember.invoke({"name": name, "kind": kind, "description": description, "content": content})


# --- Tools --------------------------------------------------------------------------------------------------------


def test_remember_writes_a_markdown_file_with_frontmatter(tmp_path: Path) -> None:
    assert remember(tmp_path, "user-hardware", "hardware", "The user's\nmachine", "Mac mini, 24 GB.") == (
        "Remembered 'user-hardware'."
    )
    assert (tmp_path / "user-hardware.md").read_text(encoding="utf-8") == (
        f"---\ndescription: The user's machine\nkind: hardware\nsaved: {date.today()}\n---\n\nMac mini, 24 GB.\n"
    )


def test_recall_and_forget(tmp_path: Path) -> None:
    recall, _, forget = memory_tools(tmp_path)
    remember(tmp_path, "user-hardware", "hardware", "d", "Mac mini.")
    assert recall.invoke({"name": "user-hardware"}).endswith("Mac mini.\n")
    assert forget.invoke({"name": "user-hardware"}) == "Forgot 'user-hardware'."
    assert recall.invoke({"name": "user-hardware"}) == "No memory is named 'user-hardware'."


def test_a_name_cannot_reach_outside_the_folder(tmp_path: Path) -> None:
    folder = tmp_path / "memory"
    assert remember(folder, "../Outside", "hardware", "d", "c") == "Remembered 'outside'."
    assert (folder / "outside.md").exists()
    assert not (tmp_path / "Outside.md").exists()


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
