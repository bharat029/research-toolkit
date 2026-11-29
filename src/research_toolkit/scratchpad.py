"""Long tool results: saved to a scratchpad, the relevant passages extracted page by page, the rest read on request.

A result over the threshold is saved under its tool call id. It is split into pages of whole lines, each page goes to
an extractor call with what the agent is looking for, and the agent gets the extracted passages plus a pointer to the
full result, which it can read page by page with `read_tool_result`.
"""

import json
import os
import re
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from langchain.agents.middleware import (
    AgentMiddleware,
    ModelRequest,
    ModelResponse,
    ToolCallRequest,
)
from langchain.messages import HumanMessage, SystemMessage, ToolMessage
from langchain.tools import BaseTool, ToolRuntime, tool
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.runnables import RunnableConfig
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.store.base import BaseStore
from langgraph.types import Command

from research_toolkit.prompts import load_prompt

# The token estimate's ratio: groot's tokenizer gives 3.1-3.5 characters per token on markdown, 2.3 on JSON.
CHARS_PER_TOKEN = 3
DEFAULT_THRESHOLD_TOKENS = 7_000
DEFAULT_PAGE_TOKENS = 7_000
# Where results go when the run has no thread_id.
TMP_THREAD = "tmp"
DEFAULT_FOLDER = Path(__file__).resolve().parents[2] / "scratchpad"
LOOKING_FOR = "looking_for"
LOOKING_FOR_DESCRIPTION = (
    "What you need from this result, as a specific question in the words the source would likely use, not the "
    "user's question copied. A long result comes back as only the passages that match it, with a way to read "
    "the rest."
)
NOTHING_RELEVANT = "NOTHING RELEVANT"
EXTRACTOR_PROMPT = load_prompt(name="extractor").format(nothing_relevant=NOTHING_RELEVANT)
EXTRACTOR_PAGE_PROMPT = load_prompt(name="extractor_page")


# --- Backends -----------------------------------------------------------------------------------------------------


class Scratchpad(ABC):
    """Where saved results live: one text per (thread, tool call id)."""

    @abstractmethod
    def save(
        self, thread_id: str, tool_call_id: str, text: str, suffix: str
    ) -> None: ...

    @abstractmethod
    def load(self, thread_id: str, tool_call_id: str) -> str | None: ...


# Ids become file and folder names, so only these characters are let through (no separators, no "..").
_SAFE_ID = re.compile(pattern=r"[\w-]+")


class FolderScratchpad(Scratchpad):
    """Saved results as files: ``<folder>/<thread_id>/<tool_call_id>.<json|md>``."""

    def __init__(self, folder: Path = DEFAULT_FOLDER) -> None:
        self.folder = folder

    def save(self, thread_id: str, tool_call_id: str, text: str, suffix: str) -> None:
        if not (_SAFE_ID.fullmatch(string=thread_id) and _SAFE_ID.fullmatch(string=tool_call_id)):
            raise ValueError(
                f"unsafe scratchpad id: thread {thread_id!r}, tool call {tool_call_id!r}"
            )
        thread_folder = self.folder / thread_id
        thread_folder.mkdir(parents=True, exist_ok=True)
        (thread_folder / f"{tool_call_id}.{suffix}").write_text(data=text, encoding="utf-8")

    def load(self, thread_id: str, tool_call_id: str) -> str | None:
        if not (_SAFE_ID.fullmatch(string=thread_id) and _SAFE_ID.fullmatch(string=tool_call_id)):
            return None
        found = sorted((self.folder / thread_id).glob(pattern=f"{tool_call_id}.*"))
        return found[0].read_text(encoding="utf-8") if found else None


class StoreScratchpad(Scratchpad):
    """Saved results in a LangGraph store: namespace ``("scratchpad", thread_id)``, key ``tool_call_id``."""

    def __init__(self, store: BaseStore) -> None:
        self.store = store

    def save(self, thread_id: str, tool_call_id: str, text: str, suffix: str) -> None:
        self.store.put(
            namespace=("scratchpad", thread_id), key=tool_call_id, value={"text": text, "suffix": suffix}
        )

    def load(self, thread_id: str, tool_call_id: str) -> str | None:
        item = self.store.get(namespace=("scratchpad", thread_id), key=tool_call_id)
        return item.value["text"] if item else None


# --- Pages --------------------------------------------------------------------------------------------------------


def estimate_tokens(text: str) -> int:
    return len(text) // CHARS_PER_TOKEN + 1


def for_saving(text: str) -> tuple[str, str]:
    """``text`` as it's saved and its file suffix: JSON pretty-printed (one value per line), anything else as is."""
    try:
        data = json.loads(s=text)
    except ValueError:
        return text, "md"
    if not isinstance(data, (dict, list)):
        return text, "md"
    return json.dumps(obj=data, ensure_ascii=False, indent=1), "json"


def split_pages(text: str, page_tokens: int) -> list[str]:
    """``text`` as pages of whole lines, each as many lines as fit ``page_tokens``; a longer line is its own page."""
    pages: list[str] = []
    lines: list[str] = []
    used = 0
    for line in text.splitlines():
        cost = estimate_tokens(text=line)
        if lines and used + cost > page_tokens:
            pages.append("\n".join(lines))
            lines = []
            used = 0
        lines.append(line)
        used += cost
    pages.append("\n".join(lines))
    return pages


def read_page(text: str, page: int, page_tokens: int) -> str:
    """One page of ``text`` with a ``[page n/N]`` footer, or why there is no such page."""
    pages = split_pages(text=text, page_tokens=page_tokens)
    if not 1 <= page <= len(pages):
        return f"There is no page {page}: this result has pages 1-{len(pages)}."
    return f"{pages[page - 1]}\n\n[page {page}/{len(pages)}]"


def thread_id(config: RunnableConfig) -> str:
    return str(config.get("configurable", {}).get("thread_id") or TMP_THREAD)


# --- Middleware ---------------------------------------------------------------------------------------------------


class LongResultMiddleware(AgentMiddleware):
    """Adds a ``looking_for`` argument to ``tool_names`` and turns their long results into extracted passages.

    Args:
        scratchpad: Where long results are saved.
        extractor: The model that reads each page (thinking off, ``max_tokens`` set).
        tool_names: The tools whose results can run long; only they get ``looking_for`` and the extraction.
        threshold_tokens: Results over this estimate are saved and extracted; default from
            ``SCRATCHPAD_THRESHOLD_TOKENS``, else 7000.
        page_tokens: The page size; default from ``SCRATCHPAD_PAGE_TOKENS``, else 7000.
        max_concurrency: Extractor calls in flight at once.
    """

    def __init__(
        self,
        scratchpad: Scratchpad,
        extractor: BaseChatModel,
        tool_names: Sequence[str],
        threshold_tokens: int | None = None,
        page_tokens: int | None = None,
        max_concurrency: int = 32,
    ) -> None:
        super().__init__()
        self.scratchpad = scratchpad
        self.extractor = extractor
        self.tool_names = frozenset(tool_names)
        self.threshold_tokens = threshold_tokens or int(
            os.environ.get(key="SCRATCHPAD_THRESHOLD_TOKENS", default=DEFAULT_THRESHOLD_TOKENS)
        )
        self.page_tokens = page_tokens or int(
            os.environ.get(key="SCRATCHPAD_PAGE_TOKENS", default=DEFAULT_PAGE_TOKENS)
        )
        self.max_concurrency = max_concurrency
        self.tools = [self._read_tool()]

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        """Show the model ``tool_names`` with a required ``looking_for``; the tools themselves ignore it."""
        tools = [
            (
                _with_looking_for(tool=t)
                if isinstance(t, BaseTool) and t.name in self.tool_names
                else t
            )
            for t in request.tools
        ]
        return handler(request.override(tools=tools))

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
    ) -> ToolMessage | Command[Any]:
        result = handler(request)
        call = request.tool_call
        if (
            call["name"] not in self.tool_names
            or not isinstance(result, ToolMessage)
            or result.status == "error"
        ):
            return result
        if estimate_tokens(text=str(result.text)) <= self.threshold_tokens:
            return result
        text, suffix = for_saving(text=str(result.text))
        self.scratchpad.save(
            thread_id=thread_id(config=request.runtime.config), tool_call_id=result.tool_call_id, text=text, suffix=suffix
        )
        pages = split_pages(text=text, page_tokens=self.page_tokens)
        looking_for = str(call["args"].get(LOOKING_FOR, ""))
        args = {k: v for k, v in call["args"].items() if k != LOOKING_FOR}
        replies = self._extract(name=call["name"], args=args, looking_for=looking_for, pages=pages)
        return result.model_copy(
            update={
                "content": _extracted_result(
                    name=call["name"], args=args, looking_for=looking_for, tool_call_id=result.tool_call_id, replies=replies
                )
            }
        )

    def _extract(
        self,
        name: str,
        args: dict[str, Any],
        looking_for: str,
        pages: list[str],
    ) -> list[str | None]:
        """One extractor call per page, in parallel; None for a page whose call failed."""
        prompts: list[LanguageModelInput] = [
            [
                SystemMessage(content=EXTRACTOR_PROMPT),
                HumanMessage(
                    content=EXTRACTOR_PAGE_PROMPT.format(
                        name=name,
                        args=json.dumps(obj=args, ensure_ascii=False),
                        looking_for=looking_for,
                        number=number,
                        total=len(pages),
                        page=page,
                    )
                ),
            ]
            for number, page in enumerate(iterable=pages, start=1)
        ]
        replies = self.extractor.batch(
            inputs=prompts,
            config={"max_concurrency": self.max_concurrency},
            return_exceptions=True,
        )
        return [
            None if isinstance(reply, Exception) else str(reply.text)
            for reply in replies
        ]

    def _read_tool(self) -> BaseTool:
        @tool(parse_docstring=True, error_on_invalid_docstring=True)
        def read_tool_result(tool_call_id: str, page: int, runtime: ToolRuntime) -> str:
            """Read one page of a long tool result that was saved instead of shown in full.

            Args:
                tool_call_id: The id the result was saved under, as given with its extracted passages.
                page: The page to read, from 1.
            """
            text = self.scratchpad.load(thread_id=thread_id(config=runtime.config), tool_call_id=tool_call_id)
            if text is None:
                return f"No saved result has the id {tool_call_id!r}."
            return read_page(text=text, page=page, page_tokens=self.page_tokens)

        return read_tool_result


def _with_looking_for(tool: BaseTool) -> dict[str, Any]:
    """``tool``'s schema as the model sees it, plus a required ``looking_for`` argument."""
    schema = convert_to_openai_tool(tool=tool)
    parameters = schema["function"]["parameters"]
    parameters["properties"][LOOKING_FOR] = {
        "type": "string",
        "description": LOOKING_FOR_DESCRIPTION,
    }
    parameters["required"] = [*parameters.get("required", []), LOOKING_FOR]
    return schema


def _extracted_result(
    name: str,
    args: dict[str, Any],
    looking_for: str,
    tool_call_id: str,
    replies: list[str | None],
) -> str:
    """What the agent gets instead of a long result: the extracted passages and how to read the rest."""
    total = len(replies)
    found = [
        f"[page {number}/{total}]\n{reply.strip()}"
        for number, reply in enumerate(iterable=replies, start=1)
        if reply is not None and not reply.strip().upper().startswith(NOTHING_RELEVANT)
    ]
    failed = [str(number) for number, reply in enumerate(iterable=replies, start=1) if reply is None]
    lines = [
        f"{name}({json.dumps(obj=args, ensure_ascii=False)}) returned a long result ({total} pages), saved under the "
        f"id {tool_call_id!r}.",
        (
            f"Passages relevant to {looking_for!r}:"
            if found
            else f"No page had passages relevant to {looking_for!r}."
        ),
        *found,
    ]
    if failed:
        lines.append(f"These pages couldn't be read for passages: {', '.join(failed)}.")
    lines.append(
        f"To read the full result, call read_tool_result with this id and a page from 1 to {total}."
    )
    return "\n\n".join(lines)
