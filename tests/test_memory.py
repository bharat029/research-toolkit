import re
from datetime import date
from pathlib import Path
from typing import get_args

from langchain.tools import ToolRuntime

from research_toolkit.memory import MemoryKind, Research, memory_index, memory_tools, read_memories
from research_toolkit.prompts import load_prompt
from research_toolkit.response import Source


def remember(folder: Path, name: str, kind: str, description: str, content: str) -> str:
    recall, remember, save_research, forget = memory_tools(folder=folder)
    return remember.invoke(input={"name": name, "kind": kind, "description": description, "content": content})


def save_research(folder: Path, name: str, research: Research | None) -> str:
    recall, remember, save_research, forget = memory_tools(folder=folder)
    runtime = ToolRuntime(state={}, context=research, config={}, stream_writer=lambda chunk: None, tool_call_id="1", store=None)
    return save_research.invoke(input={"name": name, "runtime": runtime})


QWEN = Research(
    question="Which quants fit under 20 GB?",
    report="UD-Q3_K_M is 16.6 GB.",
    gaps=["Q4_K_M's size was not found."],
    sources=[Source(tool="model_info", args={"repo_id": "unsloth/Qwen3.6-35B-A3B-GGUF"})],
)


# --- Tools --------------------------------------------------------------------------------------------------------


def test_remember_writes_a_markdown_file_with_frontmatter(tmp_path: Path) -> None:
    assert remember(folder=tmp_path, name="user-hardware", kind="hardware", description="The user's\nmachine", content="Mac mini, 24 GB.") == (
        "Remembered 'user-hardware'."
    )
    assert (tmp_path / "user-hardware.md").read_text(encoding="utf-8") == (
        f"---\ndescription: The user's machine\nkind: hardware\nsaved: {date.today()}\n---\n\nMac mini, 24 GB.\n"
    )


def test_recall_and_forget(tmp_path: Path) -> None:
    recall, _, _, forget = memory_tools(folder=tmp_path)
    remember(folder=tmp_path, name="user-hardware", kind="hardware", description="d", content="Mac mini.")
    assert recall.invoke(input={"name": "user-hardware"}).endswith("Mac mini.\n")
    assert forget.invoke(input={"name": "user-hardware"}) == "Forgot 'user-hardware'."
    assert recall.invoke(input={"name": "user-hardware"}) == "No memory is named 'user-hardware'."


def test_a_name_cannot_reach_outside_the_folder(tmp_path: Path) -> None:
    folder = tmp_path / "memory"
    assert remember(folder=folder, name="../Outside", kind="hardware", description="d", content="c") == "Remembered 'outside'."
    assert (folder / "outside.md").exists()
    assert not (tmp_path / "Outside.md").exists()


def test_save_research_saves_the_question_report_gaps_and_sources_as_they_are(tmp_path: Path) -> None:
    assert save_research(folder=tmp_path, name="qwen-quants", research=QWEN) == "Saved 'qwen-quants'."
    assert (tmp_path / "qwen-quants.md").read_text(encoding="utf-8") == (
        f"---\ndescription: Which quants fit under 20 GB?\nkind: research_history\nsaved: {date.today()}\n---\n\n"
        "## Question\n\nWhich quants fit under 20 GB?\n\n## Report\n\nUD-Q3_K_M is 16.6 GB.\n\n"
        "## Open gaps\n\n- Q4_K_M's size was not found.\n\n"
        '## Sources\n\n- model_info({"repo_id": "unsloth/Qwen3.6-35B-A3B-GGUF"})\n'
    )


def test_save_research_with_no_open_gaps_says_none(tmp_path: Path) -> None:
    save_research(folder=tmp_path, name="qwen-quants", research=Research(question="q", report="r", gaps=[], sources=[]))
    assert "## Open gaps\n\nNone.\n\n" in (tmp_path / "qwen-quants.md").read_text(encoding="utf-8")


def test_save_research_with_an_older_note_s_name_replaces_it(tmp_path: Path) -> None:
    save_research(folder=tmp_path, name="qwen-quants", research=QWEN)
    newer = Research(question=QWEN.question, report="UD-Q3_K_M is 16.4 GB.", gaps=[], sources=QWEN.sources)
    save_research(folder=tmp_path, name="qwen-quants", research=newer)
    assert [p.name for p in tmp_path.glob("*.md")] == ["qwen-quants.md"]
    assert "16.4 GB" in (tmp_path / "qwen-quants.md").read_text(encoding="utf-8")


def test_save_research_before_any_research_saves_nothing(tmp_path: Path) -> None:
    assert save_research(folder=tmp_path, name="qwen-quants", research=None) == "There is no research to save yet."
    assert not list(tmp_path.glob("*.md"))


def test_the_index_is_one_line_per_memory_by_name(tmp_path: Path) -> None:
    remember(folder=tmp_path, name="b-style", kind="preference", description="How answers are written", content="x")
    remember(folder=tmp_path, name="a-hardware", kind="hardware", description="The user's machine", content="y")
    assert memory_index(folder=tmp_path) == (
        f"a-hardware [hardware] (saved {date.today()}): The user's machine\n"
        f"b-style [preference] (saved {date.today()}): How answers are written"
    )
    assert memory_index(folder=tmp_path / "missing") == "No memories yet."


def test_a_save_never_replaces_a_memory_of_another_kind(tmp_path: Path) -> None:
    save_research(folder=tmp_path, name="qwen-quants", research=QWEN)
    assert remember(folder=tmp_path, name="qwen-quants", kind="hardware", description="d", content="c") == (
        "'qwen-quants' is a research_history memory. Choose another name."
    )
    remember(folder=tmp_path, name="user-hardware", kind="hardware", description="d", content="Mac mini.")
    assert save_research(folder=tmp_path, name="user-hardware", research=QWEN) == (
        "'user-hardware' is a hardware memory. Choose another name."
    )
    assert memory_index(folder=tmp_path) == (
        f"qwen-quants [research_history] (saved {date.today()}): Which quants fit under 20 GB?\n"
        f"user-hardware [hardware] (saved {date.today()}): d"
    )


def test_forget_keeps_research_history(tmp_path: Path) -> None:
    _, _, _, forget = memory_tools(folder=tmp_path)
    save_research(folder=tmp_path, name="qwen-quants", research=QWEN)
    assert forget.invoke(input={"name": "qwen-quants"}) == (
        "'qwen-quants' is a research_history memory, which can't be forgotten."
    )
    assert (tmp_path / "qwen-quants.md").exists()


def test_memory_kinds_match_the_supervisor_prompt() -> None:
    memory_block = load_prompt(name="supervisor").split(sep="<memory>")[1].split(sep="</memory>")[0]
    assert set(re.findall(pattern=r"^- (\w+):", string=memory_block, flags=re.MULTILINE)) == set(get_args(tp=MemoryKind))


def test_read_memories_gives_each_named_memory_of_the_kinds_without_frontmatter(tmp_path: Path) -> None:
    user: set[MemoryKind] = {"preference", "hardware", "software"}
    remember(folder=tmp_path, name="user-hardware", kind="hardware", description="The user's machine", content="Mac mini, 24 GB.")
    remember(folder=tmp_path, name="answer-style", kind="preference", description="How answers are written", content="Tables.")
    save_research(folder=tmp_path, name="qwen-quants", research=QWEN)
    names = ["answer-style", "qwen-quants", "user-hardware", "answer-style"]
    assert read_memories(folder=tmp_path, names=names, kinds=user) == "Tables.\n\nMac mini, 24 GB."
    assert read_memories(folder=tmp_path, names=names, kinds={"research_history"}).startswith("## Question\n\nWhich quants")
    assert read_memories(folder=tmp_path, names=["user-hardware", "no-such-note"], kinds=user) == "Mac mini, 24 GB."
    assert read_memories(folder=tmp_path, names=[], kinds=user) == "None."
