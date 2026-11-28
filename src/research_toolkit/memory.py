"""Memory across conversations, kept by a memory agent.

Each memory is a markdown file, ``<folder>/<name>.md``, with frontmatter: kind, description and the date it was saved.
The middleware calls the memory agent twice: before the research agent answers, its reply goes in a ``<memory>``
message just before the question; after it has answered, it reads the conversation, updates the notes about the
user and saves the question, answer and sources as they are.
"""

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Literal

import frontmatter
from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, AgentState
from langchain.messages import HumanMessage, RemoveMessage
from langchain.tools import BaseTool, ToolRuntime, tool
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import get_buffer_string
from langchain_core.runnables import Runnable
from langgraph.runtime import Runtime
from slugify import slugify

from research_toolkit.prompts import load_prompt
from research_toolkit.response import Source, sources

DEFAULT_FOLDER = Path(__file__).resolve().parents[2] / "memory"
# The kinds the memory agent writes itself; research_history notes are written by save_research.
UserKind = Literal["answer_preferences", "hardware", "software_setup"]
# The name on the message that holds the memory, so the memory agent can leave it out when it reads the conversation.
MEMORY_MESSAGE = "memory"


@dataclass
class Answer:
    """The research agent's answer, given to the memory agent's tools as runtime context after the answer."""

    question: str
    response: str
    sources: list[Source]


def memory_file(folder: Path, name: str) -> Path:
    # slugify turns any name the model writes into a safe file name ("../Notes" -> "notes").
    return folder / f"{slugify(name)}.md"


def write_memory(folder: Path, name: str, kind: str, description: str, content: str) -> str:
    """Write a memory file, replacing any memory of the same name; return its name."""
    path = memory_file(folder, name)
    note = frontmatter.Post(
        content.strip(),
        kind=kind,
        description=" ".join(description.split()),
        saved=date.today(),
    )
    folder.mkdir(parents=True, exist_ok=True)
    path.write_text(frontmatter.dumps(note) + "\n", encoding="utf-8")
    return path.stem


def research_note(answer: Answer) -> str:
    """A research_history note's content: the question, the answer and its sources, as they are."""
    calls = "\n".join(
        f"- {s.tool}({json.dumps(s.args, ensure_ascii=False)})" for s in answer.sources
    )
    return (
        f"## Question\n\n{answer.question}\n\n## Answer\n\n{answer.response}\n\n## Sources\n\n{calls}"
    )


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
    """The memory agent's tools: recall, remember, save_research and forget."""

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
    def remember(name: str, kind: UserKind, description: str, content: str) -> str:
        """Save a memory about the user, replacing any memory of the same name.

        Args:
            name: Lowercase words joined by hyphens.
            kind: answer_preferences, hardware or software_setup.
            description: One line saying briefly what the memory contains.
            content: The memory itself.
        """
        return f"Remembered {write_memory(folder, name, kind, description, content)!r}."

    @tool
    def save_research(name: str, description: str, runtime: ToolRuntime[Answer]) -> str:
        """Save the assistant's question, answer and sources, as they are, as a research_history memory,
        replacing any memory of the same name.

        Args:
            name: Lowercase words joined by hyphens. An older research_history memory's name replaces it.
            description: One line saying briefly what was asked and what was found.
        """
        if runtime.context is None:
            return "There is no answer to save yet."
        content = research_note(runtime.context)
        return f"Saved {write_memory(folder, name, 'research_history', description, content)!r}."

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

    return [recall, remember, save_research, forget]


def create_memory_agent(
    model: BaseChatModel,
    folder: Path = DEFAULT_FOLDER,
) -> Runnable:
    """The memory agent: the memory prompt and the tools on the memory files in ``folder``."""
    return create_agent(
        model,
        tools=memory_tools(folder),
        system_prompt=load_prompt("memory_agent"),
        context_schema=Answer,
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

    def ask(self, task: str, answer: Answer | None = None) -> str:
        """Send the memory agent a task, with the research agent's answer for save_research; return its reply."""
        return self.memory_agent.invoke(
            {"messages": [HumanMessage(task)]}, context=answer
        )["messages"][-1].text.strip()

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
        """Let the memory agent update the memory from the conversation and save the answer."""
        conversation = [m for m in state["messages"] if m.name != MEMORY_MESSAGE]
        text = get_buffer_string(
            conversation,
            human_prefix="User",
            ai_prefix="Assistant",
        )
        # No structured response means the research agent gave no answer, so there is no research to save.
        response = state.get("structured_response")
        answer = None
        if response is not None:
            question = [m for m in conversation if isinstance(m, HumanMessage)][-1]
            answer = Answer(question.text, response.response, sources(conversation))
        self.ask(
            load_prompt("memory_after").format(
                index=memory_index(self.folder),
                conversation=text,
            ),
            answer,
        )
