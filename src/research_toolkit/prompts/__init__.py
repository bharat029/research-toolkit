"""The prompts, one markdown file each, so they can be read and edited outside the code."""

from pathlib import Path


def load_prompt(name: str) -> str:
    """The text of ``prompts/<name>.md``."""
    return (Path(__file__).parent / f"{name}.md").read_text(encoding="utf-8")
