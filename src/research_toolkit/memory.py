"""Memory across conversations: memories as files, and the tools that read and write them.

Each memory is a markdown file, ``<folder>/<name>.md``, with frontmatter: kind, description and the date it was saved.
The supervisor reads memories and keeps the memories about the user (recall, remember, forget); after each answer a small
agent saves the question, the research report, its open gaps and the tool calls it came from, as they are
(save_research).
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
class Research:
    """A question's research, given to save_research as runtime context after the answer."""

    question: str
    report: str
    gaps: list[str]
    sources: list[Source]


def memory_file(folder: Path, name: str) -> Path:
    # slugify turns any name the model writes into a safe file name ("../Notes" -> "notes").
    return folder / f"{slugify(text=name)}.md"


def memory_kind(path: Path) -> MemoryKind:
    return cast(MemoryKind, frontmatter.load(fd=path)["kind"])


def write_memory(
    folder: Path, name: str, kind: MemoryKind, description: str, content: str
) -> str:
    """Write a memory file, replacing any memory of the same name and kind; return its name.

    Raises ValueError if a memory of another kind has the name.
    """
    path = memory_file(folder=folder, name=name)
    if path.exists() and memory_kind(path=path) != kind:
        raise ValueError(
            f"{path.stem!r} is a {memory_kind(path=path)} memory. Choose another name."
        )
    note = frontmatter.Post(
        content=content.strip(),
        kind=kind,
        description=" ".join(description.split()),
        saved=date.today(),
    )
    folder.mkdir(parents=True, exist_ok=True)
    path.write_text(data=frontmatter.dumps(post=note) + "\n", encoding="utf-8")
    return path.stem


def memory_index(folder: Path) -> str:
    """One line per memory: ``name [kind] (saved date): description``."""
    lines = []
    for path in sorted(folder.glob(pattern="*.md")):
        note = frontmatter.load(fd=path)
        lines.append(
            f"{path.stem} [{note['kind']}] (saved {note['saved']}): {note['description']}"
        )
    return "\n".join(lines) or "No memories yet."


def read_memories(folder: Path, names: list[str], kinds: set[MemoryKind]) -> str:
    """The content of each named memory of the given kinds, without its frontmatter, in the order named; a name with no
    memory of those kinds is left out. "None." when none is left."""
    paths = dict.fromkeys(memory_file(folder=folder, name=name) for name in names)
    texts = [
        frontmatter.load(fd=path).content
        for path in paths
        if path.exists() and memory_kind(path=path) in kinds
    ]
    return "\n\n".join(texts) or "None."


def memory_tools(folder: Path) -> list[BaseTool]:
    """The memory tools: recall, remember, save_research and forget."""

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
            saved = write_memory(
                folder=folder,
                name=name,
                kind=kind,
                description=description,
                content=content,
            )
        except ValueError as e:
            return str(e)
        return f"Remembered {saved!r}."

    @tool(parse_docstring=True, error_on_invalid_docstring=True)
    def save_research(name: str, runtime: ToolRuntime[Research]) -> str:
        """Save the question, the research report, its open gaps and the tool calls it came from, as they are, as a
        research_history memory, replacing any memory of the same name.

        Args:
            name: Lowercase words joined by hyphens.
        """
        research = runtime.context
        if research is None:
            return "There is no research to save yet."
        gaps = "\n".join(f"- {gap}" for gap in research.gaps) or "None."
        calls = "\n".join(
            f"- {s.tool}({json.dumps(obj=s.args, ensure_ascii=False)})"
            for s in research.sources
        )
        content = (
            f"## Question\n\n"
            f"{research.question}\n\n"
            f"## Report\n\n"
            f"{research.report}\n\n"
            f"## Open gaps\n\n"
            f"{gaps}\n\n"
            f"## Sources\n\n"
            f"{calls}"
        )
        try:
            # The question is the memory's description.
            saved = write_memory(
                folder=folder,
                name=name,
                kind="research_history",
                description=research.question,
                content=content,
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
            return (
                f"{path.stem!r} is a research_history memory, which can't be forgotten."
            )
        path.unlink()
        return f"Forgot {path.stem!r}."

    return [recall, remember, save_research, forget]
