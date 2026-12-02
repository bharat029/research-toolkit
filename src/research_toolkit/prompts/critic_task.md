<brief>
{brief}
</brief>

<report>
{report}
</report>

<comments>
{comments}
</comments>

<tool_calls>
{calls}
</tool_calls>

<task>
Check the report above against its brief and the tool results. The comments are the agent's notes to you on its report. Each line in tool_calls is one call the research agent made, as

```
id: tool(arguments)
```

read_tool_output with a call's id returns its output, one page at a time. When a call's output was long, the agent got the passages copied from all its pages for its looking_for, and could read any page with read_tool_result.
</task>
