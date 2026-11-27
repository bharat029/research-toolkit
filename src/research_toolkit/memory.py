"""Memory across conversations, kept by a memory agent.

Each memory is a markdown file, ``<folder>/<name>.md``, with frontmatter: kind, description and the date it was saved.
The middleware calls the memory agent twice: before the research agent answers, its reply goes in a ``<memory>``
message just before the question; after it has answered, it reads the conversation and updates the memory.
"""

from datetime import date
from pathlib import Path
from typing import Any, Literal

import frontmatter
from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, AgentState
from langchain.messages import HumanMessage, RemoveMessage
from langchain.tools import BaseTool, tool
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import get_buffer_string
from langchain_core.runnables import Runnable
from langgraph.runtime import Runtime
from slugify import slugify

from research_toolkit.prompts import load_prompt

DEFAULT_FOLDER = Path(__file__).resolve().parents[2] / "memory"
Kind = Literal["answer_preferences", "hardware", "software_setup", "research_history"]
# The name on the message that holds the memory, so the memory agent can leave it out when it reads the conversation.
MEMORY_MESSAGE = "memory"


def memory_file(folder: Path, name: str) -> Path:
    # slugify turns any name the model writes into a safe file name ("../Notes" -> "notes").
    return folder / f"{slugify(name)}.md"


def memory_index(folder: Path) -> str:
    """One line per memory: ``name [kind] (saved date): description``."""
    lines = []
    for path in sorted(folder.glob("*.md")):
        note = frontmatter.load(path)
        lines.append(
            f"{path.stem} [{note['kind']}] (saved {note['saved']}): {note['description']}"
        )
    return "\n".join(lines) or "No memories yet."


def memory_tools(folder: Path) -> list[BaseTool]:
    """The memory agent's tools: recall, remember and forget."""

    @tool
    def recall(name: str) -> str:
        """Read a memory in full.

        Args:
            name: The memory's name, as in the index.
        """
        path = memory_file(folder, name)
        if not path.exists():
            return f"No memory is named {name!r}."
        return path.read_text(encoding="utf-8")

    @tool
    def remember(name: str, kind: Kind, description: str, content: str) -> str:
        """Save a memory, replacing any memory of the same name.

        Args:
            name: Lowercase words joined by hyphens.
            kind: answer_preferences, hardware, software_setup or research_history.
            description: One line saying briefly what the memory contains.
            content: The memory itself.
        """
        path = memory_file(folder, name)
        note = frontmatter.Post(
            content.strip(),
            kind=kind,
            description=" ".join(description.split()),
            saved=date.today(),
        )
        folder.mkdir(parents=True, exist_ok=True)
        path.write_text(frontmatter.dumps(note) + "\n", encoding="utf-8")
        return f"Remembered {path.stem!r}."

    @tool
    def forget(name: str) -> str:
        """Delete a memory.

        Args:
            name: The memory's name, as in the index.
        """
        path = memory_file(folder, name)
        if not path.exists():
            return f"No memory is named {name!r}."
        path.unlink()
        return f"Forgot {path.stem!r}."

    return [recall, remember, forget]


def create_memory_agent(
    model: BaseChatModel,
    folder: Path = DEFAULT_FOLDER,
) -> Runnable:
    """The memory agent: the memory prompt and the tools on the memory files in ``folder``."""
    return create_agent(
        model,
        tools=memory_tools(folder),
        system_prompt=load_prompt("memory_agent"),
        name="Memory Agent",
    ).with_config(recursion_limit=20)


class MemoryMiddleware(AgentMiddleware):
    """Calls the memory agent before the research agent answers and after it has answered.

    Args:
        memory_agent: From ``create_memory_agent``.
        folder: The memory agent's folder, for the index.
    """

    def __init__(self, memory_agent: Runnable, folder: Path = DEFAULT_FOLDER) -> None:
        super().__init__()
        self.memory_agent = memory_agent
        self.folder = folder

    def ask(self, task: str) -> str:
        """Send the memory agent a task; return its reply."""
        return self.memory_agent.invoke({"messages": [HumanMessage(task)]})["messages"][
            -1
        ].text.strip()

    def before_agent(
        self, state: AgentState, runtime: Runtime
    ) -> dict[str, Any]:
        """Put what the memory agent writes for the question in a message just before it."""
        question = state["messages"][-1]
        reply = self.ask(
            load_prompt("memory_before").format(
                index=memory_index(self.folder), question=question.text
            )
        )
        # To put the memory before the question: remove the question, add the memory, add the question again.
        return {
            "messages": [
                RemoveMessage(id=question.id),
                HumanMessage(f"<memory>\n{reply}\n</memory>", name=MEMORY_MESSAGE),
                HumanMessage(question.content),
            ]
        }

    def after_agent(self, state: AgentState, runtime: Runtime) -> None:
        """Let the memory agent update the memory from the conversation."""
        conversation = [m for m in state["messages"] if m.name != MEMORY_MESSAGE]
        text = get_buffer_string(
            conversation,
            human_prefix="User",
            ai_prefix="Assistant",
        )
        self.ask(
            load_prompt("memory_after").format(
                index=memory_index(self.folder),
                conversation=text,
            )
        )
