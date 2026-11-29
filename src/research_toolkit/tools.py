import json
from datetime import datetime
from typing import Literal, Optional

import httpx2
import requests
from huggingface_hub import HfApi
from huggingface_hub import errors as hf_errors
from langchain.tools import tool
from pydantic import (
    BaseModel,
    ConfigDict,
    ValidationError,
    computed_field,
    field_validator,
)
from research_toolkit.fetch import FetchError, fetch_page
from tavily import TavilyClient
from tavily.errors import BadRequestError, ForbiddenError, InvalidAPIKeyError
from tavily.errors import TimeoutError as TavilyTimeoutError
from tavily.errors import UsageLimitExceededError


class TavilySearchResult(BaseModel):
    url: str
    title: str
    content: str
    score: float
    id: str


def _error(message: str) -> str:
    """A tool's error result, as the model sees it."""
    return json.dumps(obj={"error": message}, ensure_ascii=False)


@tool(parse_docstring=True, error_on_invalid_docstring=True)
def web_search(
    query: str,
    search_depth: Literal["basic", "advanced"] = "basic",
    topic: Optional[Literal["general", "news", "finance"]] = None,
    time_range: Optional[Literal["day", "week", "month", "year"]] = None,
    max_results: int = 10,
) -> str:
    """Search the web for information.

    Returns one entry per result: url, title, content (the excerpts), score (relevance, 0 to 1).

    Args:
        query: The query to search for.
        search_depth: How the excerpts in each result's content are made.
            "basic": up to 3 relevant excerpts of about 500 characters each.
            "advanced": up to 3 excerpts of about 800 characters each, more on topic; costs 2 credits instead of 1.
        topic: "news" for recent news, "finance" for financial sources, "general" otherwise.
        time_range: Only results from the past day, week, month or year.
        max_results: Maximum number of results to return.
    """
    tavily_client = TavilyClient()

    try:
        res = tavily_client.search(
            query=query,
            search_depth=search_depth,
            topic=topic,  # pyright: ignore[reportArgumentType]  (tavily annotates None defaults without Optional)
            time_range=time_range,  # pyright: ignore[reportArgumentType]  (tavily annotates None defaults without Optional)
            max_results=max_results,
        )
    except InvalidAPIKeyError:
        return _error(
            message="Web search is unavailable: the API key is invalid. Don't call web_search again in this run; "
            "use the other tools and say in the answer that web search failed."
        )
    # 429 rate/credit limit; 403/432/433 plan or credit limits
    except (UsageLimitExceededError, ForbiddenError):
        return _error(
            message="Web search is unavailable: the usage limit was reached. Don't call web_search again in this run; "
            "use the other tools and say in the answer that web search failed."
        )
    # Tavily's message says which argument is wrong and what it accepts
    except BadRequestError as e:
        return _error(
            message=f"Invalid arguments: {str(e).rstrip('.')}. Fix them and call web_search again."
        )
    except TavilyTimeoutError:
        return _error(
            message="Web search timed out. Try once more; if it times out again, "
            "carry on without web search and say so in the answer."
        )
    # connection failures and other HTTP statuses (e.g. 5xx)
    except requests.RequestException:
        return _error(
            message="Web search failed: the service couldn't be reached or had a server error. Try once more; "
            "if it fails again, carry on without web search and say so in the answer."
        )

    try:
        results = [
            TavilySearchResult.model_validate(obj=r).model_dump() for r in res["results"]
        ]
    except ValidationError:
        return _error(
            message="Web search returned results in an unexpected format. "
            "Carry on without web search and say so in the answer."
        )
    return json.dumps(obj=results, ensure_ascii=False)


@tool(parse_docstring=True, error_on_invalid_docstring=True)
def extract_page(url: str) -> str:
    """Read a whole web page, as markdown.

    Use this when you want to read the whole page behind a URL, not just the excerpts web_search returned for it.
    Pages can be very long.

    Returns the page as markdown, with its title as the first heading and links as absolute URLs.

    Args:
        url: The URL of the page to read.
    """
    try:
        return fetch_page(url=url)
    except FetchError as e:
        return _error(
            message=f"{e}. Don't retry this URL; use the excerpts you already have "
            "and say in the answer that the page couldn't be read."
        )


# --- Hugging Face Hub ---


class HubModel(BaseModel):
    # validate straight from huggingface_hub's ModelInfo
    model_config = ConfigDict(from_attributes=True)

    id: str
    created_at: Optional[datetime]
    downloads: Optional[int]
    likes: Optional[int]
    pipeline_tag: Optional[str]
    library_name: Optional[str]
    tags: list[str]

    @field_validator("tags", mode="before")
    @classmethod
    def _no_tags(cls, tags: list[str] | None) -> list[str]:
        return tags or []

    @computed_field
    @property
    def url(self) -> str:
        return f"https://huggingface.co/{self.id}"


class HubFile(BaseModel):
    name: str
    size: Optional[int]  # bytes

    @computed_field
    @property
    def size_human(self) -> Optional[str]:
        """Decimal units, as the Hub shows them (1 GB = 10^9 bytes)."""
        if self.size is None:
            return None
        for unit, scale in (("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
            if self.size >= scale:
                return f"{self.size / scale:.1f} {unit}"
        return f"{self.size} B"


class HubModelDetails(HubModel):
    author: Optional[str]
    last_modified: Optional[datetime]
    gated: bool | str
    # from the model card; set on quants and finetunes
    base_model: Optional[str | list[str]]
    # from safetensors or GGUF metadata
    total_parameters: Optional[int]
    gguf_architecture: Optional[str]
    context_length: Optional[int]
    files: list[HubFile]


class HubPaper(BaseModel):
    # validate straight from huggingface_hub's PaperInfo
    model_config = ConfigDict(from_attributes=True)

    # the arXiv id
    id: str
    title: str
    authors: list[str]
    published_at: Optional[datetime]
    upvotes: Optional[int]
    summary: Optional[str]  # the abstract

    @field_validator("authors", mode="before")
    @classmethod
    def _author_names(cls, authors):
        return [a.name if hasattr(a, "name") else a for a in authors or []]

    @computed_field
    @property
    def url(self) -> str:
        return f"https://huggingface.co/papers/{self.id}"

    @computed_field
    @property
    def arxiv_url(self) -> str:
        return f"https://arxiv.org/abs/{self.id}"


HUB_ERRORS = (hf_errors.HfHubHTTPError, httpx2.TransportError, ValidationError)


def _hub_error(e: Exception, tool_name: str) -> str:
    """Turn a Hub failure into a message the model can act on."""
    # anonymously, also what a private repo looks like
    if isinstance(e, hf_errors.RepositoryNotFoundError):
        message = "No such repo on the Hub (or it's private). Check the id; list_models can find the right one."
    # the server says which argument is wrong
    elif isinstance(e, hf_errors.BadRequestError):
        reason = " ".join(
            (e.server_message or "").split("\n")[0].replace("*", "").split()
        )
        message = f"Invalid arguments: {reason or 'the Hub rejected the request'}. Fix them and call {tool_name} again."
    elif isinstance(e, hf_errors.HfHubHTTPError) and e.response.status_code == 404:
        message = f"Not found on the Hub. Check the id and call {tool_name} again."
    elif isinstance(e, hf_errors.HfHubHTTPError) and e.response.status_code == 429:
        message = f"The Hub's rate limit was reached. Don't call {tool_name} again in this run; say so in the answer."
    elif isinstance(e, ValidationError):
        message = f"The Hub returned data in an unexpected format. Carry on without {tool_name} and say so in the answer."
    # other HTTP statuses (e.g. 5xx), timeouts, connection failures
    else:  
        message = (
            "The Hub couldn't be reached or had a server error. Try once more; "
            f"if it fails again, carry on without {tool_name} and say so in the answer."
        )
    return _error(message=message)


@tool(parse_docstring=True, error_on_invalid_docstring=True)
def list_models(
    search: Optional[str] = None,
    author: Optional[str] = None,
    filter: Optional[str] = None,
    pipeline_tag: Optional[str] = None,
    num_parameters: Optional[str] = None,
    sort: Optional[
        Literal["created_at", "downloads", "last_modified", "likes", "trending_score"]
    ] = None,
    limit: int = 10,
) -> str:
    """Search models on the Hugging Face Hub.

    Model ids rarely say "MoE": to find mixture-of-experts models, use filter="moe" rather than search="MoE".
    There is no date filter. Sorting by "created_at" returns the latest uploads, mostly small personal
    experiments; for notable recent models, sort by "trending_score" and check each model's created_at.

    Returns one entry per model: id, url, created_at, downloads, likes, pipeline_tag, library_name, tags. For
    file sizes, parameter counts or the base model, call model_info on the id.

    Args:
        search: Text the model id must contain, e.g. "Qwen3.6-35B-A3B".
        author: Only models from this user or organization, e.g. "unsloth".
        filter: Only models with this tag, e.g. "moe", "gguf", "text-generation", "license:apache-2.0".
        pipeline_tag: Only models for this task, e.g. "text-generation".
        num_parameters: Only models whose total parameter count is in this range, e.g. "min:10B,max:40B",
            "min:6B" or "max:128B".
        sort: Sort by this field, highest or newest first.
        limit: Maximum number of models to return.
    """
    try:
        models = HfApi().list_models(
            search=search,
            author=author,
            filter=filter,
            pipeline_tag=pipeline_tag,
            num_parameters=num_parameters,
            sort=sort,
            limit=limit,
        )
        results = [HubModel.model_validate(obj=m).model_dump(mode="json") for m in models]
    except HUB_ERRORS as e:
        return _hub_error(e=e, tool_name="list_models")
    return json.dumps(obj=results, ensure_ascii=False)


@tool(parse_docstring=True, error_on_invalid_docstring=True)
def model_info(repo_id: str) -> str:
    """Get the details of one model on the Hugging Face Hub, including the size of every file.

    Returns id, url, author, created_at, last_modified, downloads, likes, pipeline_tag, library_name, tags,
    gated, base_model (set on quants and finetunes of another model), total_parameters, gguf_architecture,
    context_length, and files (name and size in bytes; a GGUF split into "-00001-of-0000N" parts is one model
    across all its parts).

    Args:
        repo_id: The model id, e.g. "unsloth/Qwen3.6-35B-A3B-GGUF".
    """
    try:
        m = HfApi().model_info(repo_id=repo_id, files_metadata=True, timeout=30)
        card = m.card_data.to_dict() if m.card_data else {}
        gguf = m.gguf or {}
        details = HubModelDetails(
            id=m.id,
            author=m.author,
            created_at=m.created_at,
            last_modified=m.last_modified,
            downloads=m.downloads,
            likes=m.likes,
            pipeline_tag=m.pipeline_tag,
            library_name=m.library_name,
            tags=m.tags or [],
            gated=m.gated if m.gated is not None else False,
            base_model=card.get("base_model"),
            total_parameters=(
                m.safetensors.total if m.safetensors else gguf.get("total")
            ),
            gguf_architecture=gguf.get("architecture"),
            context_length=gguf.get("context_length"),
            files=[HubFile(name=s.rfilename, size=s.size) for s in m.siblings or []],
        )
    except HUB_ERRORS as e:
        return _hub_error(e=e, tool_name="model_info")
    return json.dumps(obj=details.model_dump(mode="json"), ensure_ascii=False)


@tool(parse_docstring=True, error_on_invalid_docstring=True)
def list_papers(query: str, limit: int = 5) -> str:
    """Search research papers on Hugging Face's paper pages (which mirror arXiv).

    Returns one entry per paper: id (the arXiv id), url, arxiv_url, title, authors, published_at, upvotes,
    summary (the abstract).

    Args:
        query: What to search for, e.g. "speculative decoding".
        limit: Maximum number of papers to return.
    """
    try:
        results = [
            HubPaper.model_validate(obj=p).model_dump(mode="json")
            for p in HfApi().list_papers(query=query, limit=limit)
        ]
    except HUB_ERRORS as e:
        return _hub_error(e=e, tool_name="list_papers")
    return json.dumps(obj=results, ensure_ascii=False)


@tool(parse_docstring=True, error_on_invalid_docstring=True)
def list_daily_papers(
    date: Optional[str] = None,
    sort: Literal["publishedAt", "trending"] = "trending",
    limit: int = 10,
) -> str:
    """List Hugging Face's daily papers: the papers the community picked for a given day.

    Returns one entry per paper: id (the arXiv id), url, arxiv_url, title, authors, published_at, upvotes,
    summary (the abstract).

    Args:
        date: The day, as YYYY-MM-DD. Leave it out for the latest day.
        sort: "trending" for the most upvoted first, "publishedAt" for the newest first.
        limit: Maximum number of papers to return.
    """
    try:
        results = [
            HubPaper.model_validate(obj=p).model_dump(mode="json")
            for p in HfApi().list_daily_papers(date=date, sort=sort, limit=limit)
        ]
    except HUB_ERRORS as e:
        return _hub_error(e=e, tool_name="list_daily_papers")
    return json.dumps(obj=results, ensure_ascii=False)


@tool(parse_docstring=True, error_on_invalid_docstring=True)
def paper_info(id: str) -> str:
    """Get one paper from Hugging Face's paper pages.

    Returns id, url, arxiv_url, title, authors, published_at, upvotes, summary (the abstract).

    Args:
        id: The paper's arXiv id, e.g. "2211.17192".
    """
    try:
        result = HubPaper.model_validate(obj=HfApi().paper_info(id=id)).model_dump(mode="json")
    except HUB_ERRORS as e:
        return _hub_error(e=e, tool_name="paper_info")
    return json.dumps(obj=result, ensure_ascii=False)


@tool(parse_docstring=True, error_on_invalid_docstring=True)
def read_paper(arxiv_id: str) -> str:
    """Read a paper's full text, from its HTML page on arXiv, as markdown.

    Returns the paper as markdown, with its title as the first heading. Papers can be very long.

    Args:
        arxiv_id: The paper's arXiv id, e.g. "2211.17192".
    """
    url = f"https://arxiv.org/html/{arxiv_id}"
    try:
        return fetch_page(url=url)
    except FetchError as e:
        return _error(
            message=f"{e}. arXiv has no readable HTML for this paper; use its abstract from paper_info and say "
            "in the report that the full text couldn't be read."
        )
