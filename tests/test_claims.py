from research_toolkit.claims import on_page

PAGE = "[**--spec-draft-prio**, **--prio-draft** N](#spec~9)\n:   set draft priority : 0-normal, 3-realtime\n    (default: 0)\n"


def test_a_passage_copied_without_markup_or_line_breaks_is_on_the_page() -> None:
    assert on_page(passage="[--spec-draft-prio, --prio-draft N](#spec~9) : set draft priority", page=PAGE)
    assert on_page(passage="3-realtime (default: 0)", page=PAGE)


def test_an_empty_or_invented_passage_is_not_on_the_page() -> None:
    assert not on_page(passage="  ", page=PAGE)
    assert not on_page(passage="(default: 3)", page=PAGE)
