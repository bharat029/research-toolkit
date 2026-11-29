<question>
{question}
</question>

<memory>
{memory}
</memory>

<agents>
- web: searches the web and reads pages: software docs and flags, release notes, pricing, services, news.
- hub: the Hugging Face Hub: models, their files and file sizes, downloads, quants, base models, context lengths.
- papers: research papers: searches Hugging Face's paper pages (which mirror arXiv) and its daily papers, and reads a paper's full text on arXiv.
</agents>

<brief>
The research agent sees only your brief: not the conversation and not the memory. Write it in three parts:
1. Question: the user's question in full, in their words.
2. Parts: the question broken into the simple parts a complete answer needs, one line each, each something the agent can look up directly. A part only restates what the question asks. Never name what you expect the answer to hold (flag names, options, numbers, models): the agent will go looking for them even where they don't exist.
3. From memory: from the memories above, facts the user said about themselves that bear on the question (their hardware, their software), and earlier research as leads to check again, with the tool calls they came from. Leave this part out if memory has nothing for the question.

Add nothing from your own knowledge, and don't answer the question. For example:

```
Question: What context length does Llama 3.1 8B support, and what license is it under?

Parts:
- The context length Llama 3.1 8B supports.
- The license Llama 3.1 8B is released under.
```

Not "- Check whether the context length is 128k" or "- Check whether the license is Apache 2.0": those are guesses, not parts of the question.
</brief>

<task>
Step 2, route. Choose the one research agent whose tools can answer the question above, and write its brief.
</task>
