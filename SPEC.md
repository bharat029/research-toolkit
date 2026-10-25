# Project 1, part 1: research assistant

## Goal
Ask a question; it searches the web (Tavily) and the Hugging Face Hub, and answers with citations to the sources it used. Runs on `gemma` through `ChatLlama`, with the search APIs bound directly as tools.

## Requirements
- Tools for Tavily and the Hub.
- Every citation is a source a tool returned in this run.
- Tool errors are handled inside the tool.

## How we'll tell it works

### Questions
- [x] 1. (web) Which flags does llama-server take for speculative decoding with a draft model, and what does each one do?
  - names the draft model flag (`--spec-draft-model` / `-md`), the draft length limits (`--spec-draft-n-max`, `--spec-draft-n-min`) and `--spec-draft-p-min`, each with what it does
  - uses the current flag names, not older ones like `--draft-max`
  - cites llama.cpp's own docs or source
- [x] 2. (web) What does Tavily's free tier include per month, and what happens when you run out?
  - gives the monthly credit allowance and when it resets
  - says what happens when credits run out
  - cites tavily.com
- [ ] 3. (Hub) Which GGUF quants of Qwen3.6-35B-A3B fit under 20 GB, and which repo offering them has the most downloads?
  - file sizes come from Hub file metadata, not guessed from the quant name
  - lists only files under 20 GB (multi-part files counted together)
  - names the top repo by downloads, with its download count
- [ ] 4. (Hub) Which open-weight MoE models under 40B total parameters appeared on the Hub in the last month?
  - each model listed is MoE, under 40B total, and was created in the last 30 days
  - each has a Hub link and its total/active parameter counts
  - each is a base or instruct release; quants and finetunes of an existing model don't count

### Every run
- [ ] 100% of citations appear in that run's tool results, checked by code, not by eye.
- [ ] Every citation, opened by you, supports the sentence that cites it.
- [ ] With an invalid `TAVILY_API_KEY`, a web question still finishes without an exception, and the answer says web search failed.
- [ ] Each question finishes in under 3 minutes on `gemma`.
