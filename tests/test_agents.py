from langchain.messages import AIMessage, HumanMessage, ToolMessage

from research_toolkit.response import Source, sources


def call(name: str, args: dict, id: str) -> dict:
    return {"name": name, "args": args, "id": id}


def test_sources_are_every_call_since_the_question() -> None:
    messages = [
        HumanMessage("An earlier question"),
        AIMessage("", tool_calls=[call("web_search", {"query": "old"}, "1")]),
        ToolMessage("old result", tool_call_id="1"),
        HumanMessage("The question"),
        AIMessage("", tool_calls=[call("list_models", {"search": "Qwen"}, "2"), call("model_info", {"repo_id": "a/b"}, "3")]),
        ToolMessage("models", tool_call_id="2"),
        ToolMessage("info", tool_call_id="3"),
        AIMessage("", tool_calls=[call("ResearchAgentResponse", {"response": "The answer"}, "4")]),
        ToolMessage("Returning structured response: response='The answer'", tool_call_id="4"),
    ]
    assert sources(messages) == [
        Source(tool="list_models", args={"search": "Qwen"}),
        Source(tool="model_info", args={"repo_id": "a/b"}),
    ]
