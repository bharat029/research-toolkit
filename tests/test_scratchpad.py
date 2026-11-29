import json
from pathlib import Path

import pytest
from langchain.tools import tool
from langgraph.store.memory import InMemoryStore

from research_toolkit.scratchpad import (
    LOOKING_FOR,
    FolderScratchpad,
    Scratchpad,
    StoreScratchpad,
    _extracted_result,
    _with_looking_for,
    estimate_tokens,
    for_saving,
    split_pages,
)


# --- Pages --------------------------------------------------------------------------------------------------------


def test_pages_hold_whole_lines_up_to_the_budget() -> None:
    # Each line is 29 chars: 10 estimated tokens.
    lines = [f"line {i:02d} " + "x" * 21 for i in range(10)]
    pages = split_pages(text="\n".join(lines), page_tokens=30)
    assert pages == ["\n".join(lines[i : i + 3]) for i in range(0, 9, 3)] + [lines[9]]


def test_a_line_longer_than_a_page_is_a_page_of_its_own() -> None:
    long = "y" * 300
    pages = split_pages(text=f"a\n{long}\nb", page_tokens=10)
    assert pages == ["a", long, "b"]


def test_pages_rejoin_to_the_text() -> None:
    text = "\n".join(f"{i} " + "z" * (i * 7 % 50) for i in range(200))
    assert "\n".join(split_pages(text=text, page_tokens=100)) == text


def test_the_estimate_is_characters_over_three() -> None:
    assert estimate_tokens(text="x" * 300) == 101


# --- Saving format ------------------------------------------------------------------------------------------------


def test_json_is_pretty_printed() -> None:
    text, suffix = for_saving(text=json.dumps(obj=[{"id": "a/b", "tags": ["x", "y"]}]))
    assert suffix == "json"
    assert text == '[\n {\n  "id": "a/b",\n  "tags": [\n   "x",\n   "y"\n  ]\n }\n]'


@pytest.mark.parametrize("text", ["# A page\n\nSome text.", "42", '"just a string"', "{not json"])
def test_anything_but_a_json_object_or_array_is_saved_as_is(text: str) -> None:
    assert for_saving(text=text) == (text, "md")


# --- Backends -----------------------------------------------------------------------------------------------------


@pytest.fixture(params=["folder", "store"])
def scratchpad(request: pytest.FixtureRequest, tmp_path: Path) -> Scratchpad:
    return FolderScratchpad(folder=tmp_path) if request.param == "folder" else StoreScratchpad(store=InMemoryStore())


def test_a_saved_result_loads_back_by_thread_and_id(scratchpad: Scratchpad) -> None:
    scratchpad.save(thread_id="thread-1", tool_call_id="call_abc", text="text one", suffix="md")
    scratchpad.save(thread_id="tmp", tool_call_id="call_abc", text="text two", suffix="json")
    assert scratchpad.load(thread_id="thread-1", tool_call_id="call_abc") == "text one"
    assert scratchpad.load(thread_id="tmp", tool_call_id="call_abc") == "text two"
    assert scratchpad.load(thread_id="thread-2", tool_call_id="call_abc") is None
    assert scratchpad.load(thread_id="thread-1", tool_call_id="call_other") is None


def test_the_folder_layout(tmp_path: Path) -> None:
    FolderScratchpad(folder=tmp_path).save("thread-1", "call_abc", "{}", "json")
    assert (tmp_path / "thread-1" / "call_abc.json").read_text(encoding="utf-8") == "{}"


@pytest.mark.parametrize("unsafe", ["../outside", "a/b", "a\\b", "..", ""])
def test_the_folder_refuses_ids_that_are_not_plain_names(tmp_path: Path, unsafe: str) -> None:
    folder = FolderScratchpad(folder=tmp_path / "pad")
    (tmp_path / "outside.md").write_text("secret", encoding="utf-8")
    assert folder.load(thread_id="tmp", tool_call_id=unsafe) is None
    with pytest.raises(expected_exception=ValueError):
        folder.save(thread_id="tmp", tool_call_id=unsafe, text="x", suffix="md")
    with pytest.raises(expected_exception=ValueError):
        folder.save(thread_id=unsafe, tool_call_id="call_abc", text="x", suffix="md")


# --- What the model sees ------------------------------------------------------------------------------------------


@tool
def extract_page(url: str) -> str:
    """Read a whole web page.

    Args:
        url: The URL of the page to read.
    """
    return url


def test_the_schema_gets_a_required_looking_for() -> None:
    parameters = _with_looking_for(tool=extract_page)["function"]["parameters"]
    assert parameters["required"] == ["url", LOOKING_FOR]
    assert set(parameters["properties"]) == {"url", LOOKING_FOR}


def test_a_tool_ignores_the_added_argument() -> None:
    call = {"name": "extract_page", "args": {"url": "https://x", LOOKING_FOR: "flags"}, "id": "c1", "type": "tool_call"}
    assert extract_page.invoke(input=call).content == "https://x"


def test_the_extracted_result_lists_relevant_pages_and_how_to_read_the_rest() -> None:
    replies = ["NOTHING RELEVANT", "`--model-draft`: the draft model.", None, "nothing relevant."]
    text = _extracted_result(name="extract_page", args={"url": "https://x"}, looking_for="draft flags", tool_call_id="call_1", replies=replies)
    assert text == (
        "extract_page({\"url\": \"https://x\"}) returned a long result (4 pages), saved under the id 'call_1'.\n\n"
        "Passages relevant to 'draft flags':\n\n"
        "[page 2/4]\n`--model-draft`: the draft model.\n\n"
        "These pages couldn't be read for passages: 3.\n\n"
        "To read the full result, call read_tool_result with this id and a page from 1 to 4."
    )


def test_no_relevant_pages_says_so() -> None:
    text = _extracted_result(name="list_models", args={}, looking_for="MoE models", tool_call_id="call_2", replies=["NOTHING RELEVANT"] * 2)
    assert "No page had passages relevant to 'MoE models'." in text
