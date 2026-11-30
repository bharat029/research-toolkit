import json
import re
from typing import cast

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.runnables import RunnableLambda

from research_toolkit.passages import ClaimPassage, PagePassages, on_page, passage_finder

PAGE = "[**--spec-draft-prio**, **--prio-draft** N](#spec~9)\n:   set draft priority : 0-normal, 3-realtime\n    (default: 0)\n"


def test_a_passage_copied_without_markup_or_line_breaks_is_on_the_page() -> None:
    assert on_page(passage="[--spec-draft-prio, --prio-draft N](#spec~9) : set draft priority", page=PAGE)
    assert on_page(passage="3-realtime (default: 0)", page=PAGE)


def test_an_empty_or_invented_passage_is_not_on_the_page() -> None:
    assert not on_page(passage="  ", page=PAGE)
    assert not on_page(passage="(default: 3)", page=PAGE)


class FakeFinder:
    """Copies, for each claim, the page line holding the claim's first word; "invented" claims get a passage on no
    page; a page holding BOOM fails. Also answers for a claim number that doesn't exist."""

    def __init__(self) -> None:
        self.pages: list[tuple[list[str], str]] = []

    def find(self, messages: list[BaseMessage]) -> PagePassages:
        content = str(messages[1].content)
        claims = re.findall(pattern=r"^\d+\. (.*)$", string=content.split(sep="<page>")[0], flags=re.MULTILINE)
        page = content.split(sep="<page>\n")[1].split(sep="\n</page>")[0]
        self.pages.append((claims, page))
        if "BOOM" in page:
            raise ValueError("no structured output")
        passages = [ClaimPassage(number=99, passage=page)]
        for n, claim in enumerate(iterable=claims, start=1):
            if claim.startswith("invented"):
                passage = "a line that is on no page"
            else:
                passage = next((line for line in page.splitlines() if claim.split()[0] in line), "")
            passages.append(ClaimPassage(number=n, passage=passage))
        return PagePassages(passages=passages)

    def with_structured_output(self, schema: type) -> RunnableLambda:
        return RunnableLambda(func=self.find)


OUTPUTS = {
    "a": "intro line\nalpha default 0\n**beta** default 1",
    "b": "gamma default 2\nBOOM delta default 3\nepsilon default 4",
    "c": "delta default 3\nbeta again",
}


def find(fake: FakeFinder, claims: list[dict[str, str]]) -> list[dict[str, str | None]]:
    tool = passage_finder(outputs=OUTPUTS, finder=cast(BaseChatModel, fake), page_tokens=1, max_concurrency=4)
    return json.loads(tool.invoke(input={"claims": claims}))


def test_each_claim_gets_the_passage_from_its_call_or_else_from_another_output() -> None:
    claims = [
        {"claim": "alpha is 0", "tool_call_id": "a"},
        {"claim": "beta is 1", "tool_call_id": "a"},
        # Named against the wrong call.
        {"claim": "gamma is 2", "tool_call_id": "a"},
        # Its line on the named call's page fails; the fallback finds it in c.
        {"claim": "delta is 3", "tool_call_id": "b"},
        {"claim": "epsilon is 4", "tool_call_id": "no-such-call"},
        {"claim": "zeta is 5", "tool_call_id": "c"},
        {"claim": "invented 6", "tool_call_id": "a"},
    ]
    assert find(fake=FakeFinder(), claims=claims) == [
        {"claim": "alpha is 0", "tool_call_id": "a", "passage": "alpha default 0"},
        {"claim": "beta is 1", "tool_call_id": "a", "passage": "**beta** default 1"},
        {"claim": "gamma is 2", "tool_call_id": "b", "passage": "gamma default 2"},
        {"claim": "delta is 3", "tool_call_id": "c", "passage": "delta default 3"},
        {"claim": "epsilon is 4", "tool_call_id": "b", "passage": "epsilon default 4"},
        {"claim": "zeta is 5", "passage": None},
        {"claim": "invented 6", "passage": None},
    ]


def test_no_claims_makes_no_finder_call() -> None:
    fake = FakeFinder()
    assert find(fake=fake, claims=[]) == []
    assert fake.pages == []
