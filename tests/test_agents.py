from langchain.messages import AIMessage, HumanMessage, ToolMessage

from research_toolkit.agents import _read_tool_output
from research_toolkit.response import Source, sources


def call(name: str, args: dict, id: str) -> dict:
    return {"name": name, "args": args, "id": id}


def test_sources_are_every_tool_call_of_the_research_agent() -> None:
    messages = [
        HumanMessage(content="The brief"),
        AIMessage(content="", tool_calls=[call(name="list_models", args={"search": "Qwen"}, id="1"), call(name="model_info", args={"repo_id": "a/b"}, id="2")]),
        ToolMessage(content="models", tool_call_id="1"),
        ToolMessage(content="info", tool_call_id="2"),
        AIMessage(content="The report"),
        HumanMessage(content="The validator's feedback"),
        AIMessage(content="", tool_calls=[call(name="model_info", args={"repo_id": "c/d"}, id="3")]),
        ToolMessage(content="info", tool_call_id="3"),
        AIMessage(content="The report again"),
    ]
    assert sources(messages=messages) == [
        Source(tool="list_models", args={"search": "Qwen"}),
        Source(tool="model_info", args={"repo_id": "a/b"}),
        Source(tool="model_info", args={"repo_id": "c/d"}),
    ]


def test_the_validator_reads_a_tool_output_page_by_page() -> None:
    read = _read_tool_output(outputs={"1": "line one\nline two"}, page_tokens=4)
    assert read.invoke(input={"tool_call_id": "1", "page": 2}) == "line two\n\n[page 2/2]"
    assert read.invoke(input={"tool_call_id": "1", "page": 3}) == "There is no page 3: this result has pages 1-2."
    assert read.invoke(input={"tool_call_id": "9"}) == "No tool call has the id '9'."
