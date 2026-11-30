from pathlib import Path
from typing import get_args

from research_toolkit import prompts
from research_toolkit.prompts import PromptName


def test_prompt_names_match_the_prompt_files() -> None:
    files = {path.stem for path in Path(prompts.__file__).parent.glob(pattern="*.md")}
    assert set(get_args(tp=PromptName)) == files
