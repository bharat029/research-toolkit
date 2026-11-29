"""The critic's claim check: the passage about each claim found in the tool outputs, one checker call per page, in
parallel, without thinking. The critic judges each claim against its passage.

Each claim is looked up on every page of the call the critic names; a claim that call has no passage about is then
looked up in every other output. A checker copies the passage, and code keeps it only if it is on the page.
"""

import json
import re
from typing import Any

from langchain.messages import HumanMessage, SystemMessage
from langchain.tools import BaseTool, tool
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from pydantic import BaseModel, Field

from research_toolkit.prompts import load_prompt
from research_toolkit.scratchpad import split_pages

CHECKER_PROMPT = load_prompt(name="checker")
CHECKER_PAGE_PROMPT = load_prompt(name="checker_page")
# Markdown escapes ("f8\_e4m3") and emphasis marks are dropped before comparing, so a passage copied without them
# still matches the page.
_MARKUP = re.compile(pattern=r"[\\*`]")


class Claim(BaseModel):
    claim: str = Field(description="One claim from the report: a name, number, version or fact, as the report states it.")
    tool_call_id: str = Field(description="The id of the call you expect it came from, as in tool_calls.")


class ClaimCheck(BaseModel):
    number: int = Field(description="The claim's number, as in claims.")
    passage: str = Field(
        description="The lines of the page about the claim, copied word for word; empty if the page has none."
    )


class PageCheck(BaseModel):
    """What this page says about each claim."""

    checks: list[ClaimCheck] = Field(description="One check per claim, in the order of claims.")


def normalized(text: str) -> str:
    return " ".join(_MARKUP.sub(repl="", string=text).split())


def on_page(passage: str, page: str) -> bool:
    return bool(passage.strip()) and normalized(text=passage) in normalized(text=page)


def claim_checker(
    outputs: dict[str, str],
    checker: BaseChatModel,
    page_tokens: int,
    max_concurrency: int,
) -> BaseTool:
    """The critic's check_claims tool over the research agent's tool outputs, by tool call id."""
    structured = checker.with_structured_output(schema=PageCheck)

    def check(jobs: dict[str, list[str]]) -> dict[str, list[str | None]]:
        """For each output (by tool call id) and its claims, each claim's passage or None, from one checker call per
        page of every output, all in one batch."""
        work: list[tuple[str, str]] = []
        prompts: list[LanguageModelInput] = []
        for tool_call_id, claims in jobs.items():
            numbered = "\n".join(f"{n}. {c}" for n, c in enumerate(iterable=claims, start=1))
            for page in split_pages(text=outputs[tool_call_id], page_tokens=page_tokens):
                work.append((tool_call_id, page))
                content = CHECKER_PAGE_PROMPT.format(claims=numbered, page=page)
                prompts.append([SystemMessage(content=CHECKER_PROMPT), HumanMessage(content=content)])
        replies = structured.batch(inputs=prompts, config={"max_concurrency": max_concurrency}, return_exceptions=True)
        found: dict[str, list[str | None]] = {tool_call_id: [None] * len(claims) for tool_call_id, claims in jobs.items()}
        for (tool_call_id, page), reply in zip(work, replies):
            if not isinstance(reply, PageCheck):
                continue
            passages = found[tool_call_id]
            for c in reply.checks:
                index = c.number - 1
                if 0 <= index < len(passages) and passages[index] is None and on_page(passage=c.passage, page=page):
                    passages[index] = c.passage.strip()
        return found

    @tool(parse_docstring=True, error_on_invalid_docstring=True)
    def check_claims(claims: list[Claim]) -> str:
        """Find the passage about each claim in the tool outputs.

        Each claim is looked up on every page of the call you name, then in every other output if that call has no
        passage about it. Returns, for each claim, the call and the passage about it, copied from the output, or a
        null passage if no output has one.

        Args:
            claims: The claims to look up, each with the call you expect it came from.
        """
        results: list[dict[str, Any]] = [{"claim": c.claim, "passage": None} for c in claims]

        def run(jobs: dict[str, list[int]]) -> None:
            found = check(jobs={t: [claims[i].claim for i in indexes] for t, indexes in jobs.items()})
            for tool_call_id, indexes in jobs.items():
                for i, passage in zip(indexes, found[tool_call_id]):
                    if passage is not None and results[i]["passage"] is None:
                        results[i] = {"claim": claims[i].claim, "tool_call_id": tool_call_id, "passage": passage}

        named: dict[str, list[int]] = {}
        for i, c in enumerate(iterable=claims):
            if c.tool_call_id in outputs:
                named.setdefault(c.tool_call_id, []).append(i)
        run(jobs=named)
        missing = [i for i, result in enumerate(iterable=results) if result["passage"] is None]
        others = {
            tool_call_id: [i for i in missing if claims[i].tool_call_id != tool_call_id] for tool_call_id in outputs
        }
        run(jobs={tool_call_id: indexes for tool_call_id, indexes in others.items() if indexes})
        return json.dumps(obj=results, ensure_ascii=False, indent=2)

    return check_claims
