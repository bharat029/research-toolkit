# Prompts

Every prompt the agents use, in the order a question meets them. A system prompt is the agent's standing instructions; a task message is sent at a step, with its `{placeholders}` filled in at run time.

## Supervisor

| File | Sent as | What it holds |
|---|---|---|
| [supervisor.md](supervisor.md) | system prompt | Its role, the memory kinds and rules, which research agent gets which question, how to write the brief, and how to answer |
| [supervisor_index.md](supervisor_index.md) | task message, just before each question | The memory index as it is then (`{index}`) |

## Research agents

| File | Sent as | What it holds |
|---|---|---|
| [web_agent.md](web_agent.md) | system prompt (web agent) | Reading the brief, which sources to prefer, what the report and the comments to the critic hold |
| [hub_agent.md](hub_agent.md) | system prompt (Hub agent) | The same, with the Hub's rules: sizes and architecture from the tools, telling an original from a changed model |
| [papers_agent.md](papers_agent.md) | system prompt (papers agent) | The same, with the paper tools' rules: full text for numbers, which paper the question means |
| [research_brief.md](research_brief.md) | first task message | The supervisor's brief (`{brief}`) and earlier research on the question as leads (`{leads}`) |
| [research_feedback.md](research_feedback.md) | task message after each critic round with gaps | The critic's gaps (`{gaps}`) and the brief again (`{brief}`) |

## Critic

| File | Sent as | What it holds |
|---|---|---|
| [critic.md](critic.md) | system prompt | What it checks (coverage of every part, support for every claim, complete listings, consistency) and how to write the verdict |
| [critic_task.md](critic_task.md) | task message, once per report | The brief, the report, the agent's comments and one line per tool call (`{brief}`, `{report}`, `{comments}`, `{calls}`) |

## Long tool results

Tool outputs over the page size are split into pages; an extractor copies what the agent was looking for from each page.

| File | Sent as | What it holds |
|---|---|---|
| [extractor.md](extractor.md) | system prompt | How to copy the relevant passages, and the reply when a page has none (`{nothing_relevant}`) |
| [extractor_page.md](extractor_page.md) | task message, one per page | The tool call, what the agent was looking for and one page (`{name}`, `{args}`, `{looking_for}`, `{number}`, `{total}`, `{page}`) |

## Checking claims

The critic's finders copy the passage about each claim from each page, in parallel.

| File | Sent as | What it holds |
|---|---|---|
| [finder.md](finder.md) | system prompt | How to find the lines about each claim, whatever value the page gives |
| [finder_page.md](finder_page.md) | task message, one per page | The numbered claims and one page (`{claims}`, `{page}`) |

## Saver

| File | Sent as | What it holds |
|---|---|---|
| [research_save.md](research_save.md) | system prompt | How to name the saved research, reusing an earlier memory's name for the same question |
| [research_save_task.md](research_save_task.md) | task message, after each answer | The memory index and the question (`{index}`, `{question}`) |
