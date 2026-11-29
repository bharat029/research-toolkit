"""The prompts, one markdown file each, so they can be read and edited outside the code."""

from pathlib import Path
from typing import Literal

# One name per file in this folder.
PromptName = Literal[
    "extractor",
    "extractor_page",
    "hub_agent",
    "papers_agent",
    "research_feedback",
    "research_save",
    "research_save_task",
    "supervisor",
    "supervisor_answer",
    "supervisor_memory",
    "supervisor_route",
    "validator",
    "validator_task",
    "web_agent",
]


def load_prompt(name: PromptName) -> str:
    """The text of ``prompts/<name>.md``."""
    return (Path(__file__).parent / f"{name}.md").read_text(encoding="utf-8")
