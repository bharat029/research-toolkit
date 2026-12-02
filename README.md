# Research toolkit

A research assistant that runs on local models. Ask it a question; it sends the question to a research agent (web, Hugging Face Hub or papers), a critic checks the agent's report against the tool results it came from, and the answer comes back with the report, any open gaps and the tool calls behind it. It remembers what you tell it about yourself and what it has researched.

Built with LangChain and LangGraph, for llama.cpp's `llama-server`.

## How it works

```mermaid
flowchart TD
    Q["Your question"] --> I["Before the supervisor runs:<br/>the memory index is put just before the question"]
    M[("memory/<br/>preference · hardware · software · research_history")]
    M -. "index" .-> I
    I --> S["Supervisor<br/>tools: recall, remember, forget, research"]
    S -. "recall, remember, forget" .-> M
    S -- "brief: the question, with preferences, hardware and software worked in,<br/>and its parts; names earlier research as leads" --> R
    M -. "leads: the named research_history memories" .-> R
    subgraph RT ["research tool"]
        R["Research agent<br/>web · hub · papers"] -- "report + comments" --> C["Critic<br/>checks every part and every claim against the tool results"]
        C -- "gaps, up to 3 rounds" --> R
    end
    C -- "final report + open gaps" --> S
    S --> A["Answer"]
    A --> V["After the answer: saver<br/>names the research, reusing an earlier name for the same question"]
    V -- "question, report, open gaps, sources" --> M
```

Solid arrows are the flow of a question; dotted arrows are memory reads and writes.

- **Supervisor.** Saves what you say about yourself (preferences, hardware, software) to memory and works it into the question. It sends the question, broken into parts, to the one research agent whose tools can answer it, with earlier research on the question as leads. It answers from the final report and its open gaps. A message with no question gets no research.
- **Research agents.** Each has its own tools and hands the critic a report (only what answers the question) and comments (parts it couldn't find, parts it reworked and why, replies to feedback).
- **Critic.** Checks that every part of the brief is answered and that every claim is in a tool result. To check claims against long tool outputs, it fans out parallel finder calls, one per page, that copy the passage about each claim. A report with gaps goes back to the research agent, for up to 3 rounds of feedback.
- **Saver.** After each answer, saves the question, report, open gaps and sources as a `research_history` memory, reusing the name of earlier research on the same question.

## Tools

| Agent | Tools |
|---|---|
| web | `web_search` (Tavily), `extract_page` (fetches a page as markdown) |
| hub | `list_models`, `model_info` (file sizes, downloads, base models, architecture) |
| papers | `list_papers`, `paper_info`, `list_daily_papers`, `read_paper` (full text from arXiv) |

Long outputs (pages, model listings, papers) over 7,000 tokens are saved to a scratchpad. The agent gets the passages copied from every page for what it was looking for, and can read any page.

## Memory

Memories are markdown files with frontmatter (`kind`, `description`, `saved`) in `memory/`. There are four kinds: `preference`, `hardware`, `software` and `research_history`. The supervisor sees an index of them before each question and reads any it needs with `recall`.

## Requirements

- Python 3.13 and [uv](https://docs.astral.sh/uv/).
- An OpenAI-compatible `llama-server` (llama.cpp), for example behind llama-swap, serving a model with tool calling and an `enable_thinking` chat-template switch (e.g. Qwen3.x). Agents are pinned to slots 0–3, and the critic's finders run up to 24 calls in parallel, so the server needs enough parallel slots (`-np`).
- A [Tavily](https://tavily.com) API key for web search.
- Optional: a Hugging Face token (higher Hub rate limits), and Node.js with npm. With Node.js, pages are extracted with Mozilla's Readability.js, installed on first use; without it, with a pure-Python extractor that drops link targets.

## Setup

```powershell
uv sync
```

Create a `.env`:

```
LLAMA_BASE_URL=http://localhost:8080
TAVILY_API_KEY=tvly-...
HF_TOKEN=hf_...
```

## Usage

```python
from dotenv import load_dotenv
from langchain.messages import HumanMessage
from research_toolkit.agents import create_research_agent

load_dotenv()
# model: the llama-server / llama-swap model name
agent = create_research_agent(model="groot-fan")
result = agent.invoke({"messages": [HumanMessage("Which GGUF quants of Qwen3.6-35B-A3B fit under 20 GB?")]})

print(result["messages"][-1].text)
print(result["report"], result["gaps"], result["sources"])
```

`result["exchange"]` holds every report and verdict of the research, in order. `SPEC.md` has the test questions and what each answer must contain.

## Prompts

Every prompt the agents use is a markdown file in [`src/research_toolkit/prompts/`](src/research_toolkit/prompts/), readable on its own. [Its README](src/research_toolkit/prompts/README.md) lists each one: which agent gets it, when, and what it holds.

## Tests

```powershell
uv run pytest
```

The tests make no model calls.

## License

MIT, see [LICENSE](LICENSE). `fetch.py` is adapted from the MCP fetch server (MIT, Anthropic, PBC); its notice is in the same file.
