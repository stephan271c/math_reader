from __future__ import annotations

from doc_processing.research_pipeline.s02_tex_extract.latex_utils.syntax.comments import (
    is_position_commented,
)


def test_is_position_commented_detects_unescaped_percent_only() -> None:
    text = "alpha \\% literal\nbeta % comment \\label{x}\n"
    assert not is_position_commented(text, text.index("literal"))
    assert is_position_commented(text, text.index("\\label"))
