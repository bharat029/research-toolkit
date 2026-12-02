# Project 1: research toolkit

## Goal
Ask a question; a supervisor sends it to one research agent (web, Hugging Face Hub or papers), a critic checks the agent's report against the tool results, and the supervisor answers from the reviewed report, with the tool calls behind it kept as sources. It remembers what the user says about themselves and its earlier research. Runs on local models through `ChatLlama`.

## Requirements
- Tools for Tavily, the Hub and papers.
- The sources are the tool calls (tool and arguments) the research agent made in this run.
- Tool errors are handled inside the tool.

## How we'll tell it works

### Questions
- [x] 1. (web) Which flags does llama-server take for speculative decoding with a draft model, and what does each one do?
  - names the draft model flag (`--spec-draft-model` / `-md`), the draft length limits (`--spec-draft-n-max`, `--spec-draft-n-min`) and `--spec-draft-p-min`, each with what it does
  - uses the current flag names, not older ones like `--draft-max`
  - the sources returned llama.cpp's own docs or source (a page from them, or a search result from them)
- [x] 2. (web) What does Tavily's free tier include per month, and what happens when you run out?
  - gives the monthly credit allowance and when it resets
  - says what happens when credits run out
  - the sources returned tavily.com (a page from it, or a search result from it)
- [x] 3. (Hub) Which GGUF quants of the original (not finetuned) Qwen3.6-35B-A3B fit under 20 GB, and which repo offering them has the most downloads?
  - file sizes come from Hub file metadata, not guessed from the quant name
  - lists only files under 20 GB (multi-part files counted together)
  - names the top repo by downloads, with its download count
- [x] 4. (Hub) What are the latest ternary models available by PrismML?
  - finds PrismML's Hub account from the tools, not assumed
  - lists its ternary models newest first, each with its date from the Hub
  - a model counts as ternary only if its repo (tags, files or card) says so, not from its name alone

### Every run
- [x] 100% of the sources match a call made in that run: code collects them from the run's tool calls, not the model.
- [x] With an invalid `TAVILY_API_KEY`, a web question still finishes without an exception, and the answer says web search failed.
