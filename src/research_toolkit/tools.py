import json
from typing import Literal, Optional

from langchain.tools import tool
import requests
from pydantic import BaseModel, Field, ValidationError
from tavily import TavilyClient
from tavily.errors import (
    BadRequestError,
    ForbiddenError,
    InvalidAPIKeyError,
    UsageLimitExceededError,
)
from tavily.errors import TimeoutError as TavilyTimeoutError


class TavilySearchResult(BaseModel):
    url: str
    title: str
    content: str
    score: float
    raw_content: Optional[str]
    id: str


@tool
def web_search(
    query: str,
    search_depth: Literal["basic", "advanced"] = "basic",
    topic: Optional[Literal["general", "news", "finance"]] = None,
    time_range: Optional[Literal["day", "week", "month", "year"]] = None,
    include_raw_content: bool = False,
    max_results: int = 10,
) -> str:
    """Search the web for information.

    Each result's content is a few excerpts from the page that match the query, not the whole page.
    A "[...]" in content marks page text that was skipped between excerpts, and the last excerpt can stop
    mid-section: the page says more than you see.

    How to search:
        1. Start with search_depth "basic". Repeat this step for follow-up questions.
        2. If the excerpts are off-topic or too thin to answer the question, search again with "advanced":
           longer excerpts that stay closer to the query, at twice the cost.
        3. If one result looks right but its excerpts aren't enough, read that page with extract_page.
           Use include_raw_content only when you need several whole pages at once; it makes the results very long.

    Args:
        query: The query to search for.
        search_depth: How the excerpts in each result's content are made.
            "basic": up to 3 relevant excerpts of about 500 characters each.
            "advanced": up to 3 excerpts of about 800 characters each, more on topic; costs 2 credits instead of 1.
        topic: "news" for recent news, "finance" for financial sources, "general" otherwise.
        time_range: Only results from the past day, week, month or year.
        include_raw_content: Also return each page in full, as markdown. Pages can be very long.
        max_results: Maximum number of results to return.

    Returns:
        One entry per result: url, title, content (the excerpts), score (relevance, 0 to 1), raw_content (the full page, or None).
    """
    tavily_client = TavilyClient()

    try:
        res = tavily_client.search(
            query=query,
            search_depth=search_depth,
            topic=topic,  # pyright: ignore[reportArgumentType]  (tavily annotates None defaults without Optional)
            time_range=time_range,  # pyright: ignore[reportArgumentType]  (tavily annotates None defaults without Optional)
            include_raw_content=include_raw_content,
            max_results=max_results,
        )
    except InvalidAPIKeyError:
        return json.dumps(
            {
                "error": "Web search is unavailable: the API key is invalid. Don't call web_search again in this run; "
                "use the other tools and say in the answer that web search failed."
            },
            ensure_ascii=False,
        )
    except (
        UsageLimitExceededError,
        ForbiddenError,
    ):  # 429 rate/credit limit; 403/432/433 plan or credit limits
        return json.dumps(
            {
                "error": "Web search is unavailable: the usage limit was reached. Don't call web_search again in this run; "
                "use the other tools and say in the answer that web search failed."
            },
            ensure_ascii=False,
        )
    except (
        BadRequestError
    ) as e:  # Tavily's message says which argument is wrong and what it accepts
        return json.dumps(
            {
                "error": f"Invalid arguments: {str(e).rstrip('.')}. Fix them and call web_search again."
            },
            ensure_ascii=False,
        )
    except TavilyTimeoutError:
        return json.dumps(
            {
                "error": "Web search timed out. Try once more; if it times out again, "
                "carry on without web search and say so in the answer."
            },
            ensure_ascii=False,
        )
    except (
        requests.RequestException
    ):  # connection failures and other HTTP statuses (e.g. 5xx)
        return json.dumps(
            {
                "error": "Web search failed: the service couldn't be reached or had a server error. Try once more; "
                "if it fails again, carry on without web search and say so in the answer."
            },
            ensure_ascii=False,
        )

    try:
        results = [
            TavilySearchResult.model_validate(r).model_dump() for r in res["results"]
        ]
    except ValidationError:
        return json.dumps(
            {
                "error": "Web search returned results in an unexpected format. "
                "Carry on without web search and say so in the answer."
            },
            ensure_ascii=False,
        )
    return json.dumps(results, ensure_ascii=False)


class TavilyExtractResult(BaseModel):
    url: str
    raw_content: str


@tool
def extract_page(url: str) -> str:
    """Read a whole web page, as markdown.

    Use this when you want to read the whole page behind a URL, not just the excerpts web_search returned for it.
    Pages can be very long.

    Args:
        url: The URL of the page to read.

    Returns:
        The page: url, raw_content (the full page as markdown).
    """
    tavily_client = TavilyClient()

    try:
        res = tavily_client.extract(urls=url, format="markdown")
    except InvalidAPIKeyError:
        return json.dumps(
            {
                "error": "Page extraction is unavailable: the API key is invalid. Don't call extract_page again in this run; "
                "use the excerpts you already have and say in the answer that the page couldn't be read."
            },
            ensure_ascii=False,
        )
    except (
        UsageLimitExceededError,
        ForbiddenError,
    ):  # 429 rate/credit limit; 403/432/433 plan or credit limits
        return json.dumps(
            {
                "error": "Page extraction is unavailable: the usage limit was reached. Don't call extract_page again in this run; "
                "use the excerpts you already have and say in the answer that the page couldn't be read."
            },
            ensure_ascii=False,
        )
    except (
        BadRequestError
    ) as e:  # Tavily's message says which argument is wrong and what it accepts
        return json.dumps(
            {
                "error": f"Invalid arguments: {str(e).rstrip('.')}. Fix them and call extract_page again."
            },
            ensure_ascii=False,
        )
    except TavilyTimeoutError:
        return json.dumps(
            {
                "error": "Reading the page timed out. Try once more; if it times out again, "
                "use the excerpts you already have and say so in the answer."
            },
            ensure_ascii=False,
        )
    except (
        requests.RequestException
    ):  # connection failures and other HTTP statuses (e.g. 5xx)
        return json.dumps(
            {
                "error": "Page extraction failed: the service couldn't be reached or had a server error. Try once more; "
                "if it fails again, use the excerpts you already have and say so in the answer."
            },
            ensure_ascii=False,
        )

    if res["failed_results"]:  # the page itself couldn't be fetched (e.g. "404 page not found"); still HTTP 200
        return json.dumps(
            {
                "error": f"Couldn't read {url}: {res['failed_results'][0]['error']}. "
                "Don't retry this URL; use the excerpts you already have."
            },
            ensure_ascii=False,
        )

    try:
        result = TavilyExtractResult.model_validate(res["results"][0]).model_dump()
    except (ValidationError, IndexError):
        return json.dumps(
            {
                "error": "Page extraction returned the page in an unexpected format. "
                "Use the excerpts you already have and say so in the answer."
            },
            ensure_ascii=False,
        )
    return json.dumps(result, ensure_ascii=False)
