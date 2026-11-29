"""Memory across conversations: memories as files, and the tools that read and write them.

Each memory is a markdown file, ``<folder>/<name>.md``, with frontmatter: kind, description and the date it was saved.
The supervisor reads memories and keeps the memories about the user (recall, remember, forget); after each answer a small
agent saves the question, the answer and the tool calls it came from, as they are (save_research).
"""

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Literal, cast

import frontmatter
from langchain.tools import BaseTool, ToolRuntime, tool
from slugify import slugify

from research_toolkit.response import Source

DEFAULT_FOLDER = Path(__file__).resolve().parents[2] / "memory"
# The kinds remember writes; research_history memories are written by save_research.
UserKind = Literal["preference", "hardware", "software"]
MemoryKind = Literal[UserKind, "research_history"]


@dataclass
class Answer:
    """The supervisor's answer, given to save_research as runtime context after the answer."""

    question: str
    response: str
    sources: list[Source]


def memory_file(folder: Path, name: str) -> Path:
    # slugify turns any name the model writes into a safe file name ("../Notes" -> "notes").
    return folder / f"{slugify(text=name)}.md"


def memory_kind(path: Path) -> MemoryKind:
    return cast(MemoryKind, frontmatter.load(fd=path)["kind"])


def write_memory(folder: Path, name: str, kind: MemoryKind, description: str, content: str) -> str:
    """Write a memory file, replacing any memory of the same name and kind; return its name.

    Raises ValueError if a memory of another kind has the name.
    """
    path = memory_file(folder=folder, name=name)
    if path.exists() and memory_kind(path=path) != kind:
        raise ValueError(f"{path.stem!r} is a {memory_kind(path=path)} memory. Choose another name.")
    note = frontmatter.Post(
        content=content.strip(),
        kind=kind,
        description=" ".join(description.split()),
        saved=date.today(),
    )
    folder.mkdir(parents=True, exist_ok=True)
    path.write_text(data=frontmatter.dumps(post=note) + "\n", encoding="utf-8")
    return path.stem


def research_note(answer: Answer) -> str:
    """A research_history memory's content: the question, the answer and its sources, as they are."""
    calls = "\n".join(
        f"- {s.tool}({json.dumps(obj=s.args, ensure_ascii=False)})" for s in answer.sources
    )
    return (
        f"## Question\n\n{answer.question}\n\n## Answer\n\n{answer.response}\n\n## Sources\n\n{calls}"
    )


def memory_index(folder: Path) -> str:
    """One line per memory: ``name [kind] (saved date): description``."""
    lines = []
    for path in sorted(folder.glob(pattern="*.md")):
        note = frontmatter.load(fd=path)
        lines.append(
            f"{path.stem} [{note['kind']}] (saved {note['saved']}): {note['description']}"
        )
    return "\n".join(lines) or "No memories yet."


def read_memories(folder: Path, names: list[str]) -> str:
    """The full text of each named memory, in the order named; a name with no memory is left out. "None." when none is
    left."""
    paths = dict.fromkeys(memory_file(folder=folder, name=name) for name in names)
    texts = [path.read_text(encoding="utf-8") for path in paths if path.exists()]
    return "\n\n".join(texts) or "None."


def memory_tools(folder: Path) -> list[BaseTool]:
    """The memory agent's tools: recall, remember, save_research and forget."""

    @tool(parse_docstring=True, error_on_invalid_docstring=True)
    def recall(name: str) -> str:
        """Read a memory in full.

        Args:
            name: The memory's name, as in the index.
        """
        path = memory_file(folder=folder, name=name)
        if not path.exists():
            return f"No memory is named {name!r}."
        return path.read_text(encoding="utf-8")

    @tool(parse_docstring=True, error_on_invalid_docstring=True)
    def remember(name: str, kind: UserKind, description: str, content: str) -> str:
        """Save a memory about the user, replacing any memory of the same name.

        Args:
            name: Lowercase words joined by hyphens.
            kind: preference, hardware or software.
            description: One line saying briefly what the memory contains.
            content: The memory itself.
        """
        try:
            saved = write_memory(folder=folder, name=name, kind=kind, description=description, content=content)
        except ValueError as e:
            return str(e)
        return f"Remembered {saved!r}."

    @tool(parse_docstring=True, error_on_invalid_docstring=True)
    def save_research(name: str, description: str, runtime: ToolRuntime[Answer]) -> str:
        """Save the question, the answer and the tool calls it came from, as they are, as a research_history
        memory, replacing any memory of the same name.

        Args:
            name: Lowercase words joined by hyphens.
            description: One line saying briefly what was asked and what was found.
        """
        if runtime.context is None:
            return "There is no answer to save yet."
        content = research_note(answer=runtime.context)
        try:
            saved = write_memory(
                folder=folder, name=name, kind="research_history", description=description, content=content
            )
        except ValueError as e:
            return str(e)
        return f"Saved {saved!r}."

    @tool(parse_docstring=True, error_on_invalid_docstring=True)
    def forget(name: str) -> str:
        """Delete a memory about the user.

        Args:
            name: The memory's name, as in the index.
        """
        path = memory_file(folder=folder, name=name)
        if not path.exists():
            return f"No memory is named {name!r}."
        if memory_kind(path=path) == "research_history":
            return f"{path.stem!r} is a research_history memory, which can't be forgotten."
        path.unlink()
        return f"Forgot {path.stem!r}."

    return [recall, remember, save_research, forget]

