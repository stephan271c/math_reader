from __future__ import annotations

import shutil
from pathlib import Path
import re

from app.ingestion.ocr_providers.mineru_runtime import (
    AvailableMineruRuntime,
    MineruExecutionContext,
    MineruInvocationSettings,
    MineruRawOutput,
)

FIXTURE_ROOT = Path(__file__).parents[2] / "fixtures" / "mineru"


def assert_canonical_blocks_follow_markdown_order(
    *,
    markdown: str,
    pages: list[list[dict[str, object]]],
) -> None:
    """Independent oracle for the provider's stable monotonic-content promise."""

    cursor = 0
    folded = markdown.casefold()
    for page in pages:
        for block in page:
            content = block.get("content")
            if not isinstance(content, str) or not content.strip():
                continue
            tokens = re.findall(r"\S+", content)
            assert tokens
            for token in tokens:
                found = folded.find(token.casefold(), cursor)
                assert found >= 0, (token, content)
                cursor = found + len(token)


def _invocation() -> MineruInvocationSettings:
    return MineruInvocationSettings()


def _spans(field: str, *spans: dict[str, object]) -> dict[str, object]:
    return {field: list(spans)}


def _text(content: str) -> dict[str, object]:
    return {"type": "text", "content": content}


def _block(
    native_label: str,
    content: object,
    *,
    bbox: list[int] | None = None,
) -> dict[str, object]:
    return {
        "type": native_label,
        "content": content,
        "bbox": bbox or [10, 20, 300, 60],
    }


def _paired_semantics_fixture() -> tuple[str, object]:
    markdown = (
        "# Title\n\n"
        "left $x_y$ and [source](https://example.test)\n\n"
        "\\- first\\_name\\*  \nsecond\n\n"
        "reference one\n\nreference two\n\n"
        "$$\nz = 1\n$$\n\n"
        "Table caption\n\n<table><tr><td>A</td></tr></table>\n\n"
        "Code caption\n\n```python\nspecial_op = 1\n```\n\nCode note\n\n"
        '<div class="mineru-algorithm" '
        'style="white-space: pre-wrap; font-family:monospace;">\n'
        "step $n_1 &gt; 0$\n</div>\n\n"
        "![](images/image.png)  \nImage caption\n\n"
        "![](./images/chart.png)\nChart  \ncaption\n"
    )
    payload = [
        [
            _block(
                "title",
                {"title_content": [_text("Title")], "level": 1},
                bbox=[11, 21, 301, 61],
            ),
            _block(
                "paragraph",
                _spans(
                    "paragraph_content",
                    _text("left "),
                    {"type": "equation_inline", "content": "x_y"},
                    _text(" and "),
                    {
                        "type": "hyperlink",
                        "content": "source",
                        "url": "https://example.test",
                        "children": [_text("source")],
                    },
                ),
            ),
            _block(
                "list",
                {
                    "list_type": "text_list",
                    "list_items": [
                        {
                            "item_type": "text",
                            "item_content": [_text("- first_name*")],
                        },
                        {"item_type": "text", "item_content": [_text("second")]},
                    ],
                },
            ),
            _block(
                "index",
                {
                    "list_type": "reference_list",
                    "list_items": [
                        {
                            "item_type": "text",
                            "item_content": [_text("reference one")],
                        },
                        {
                            "item_type": "text",
                            "item_content": [_text("reference two")],
                        },
                    ],
                },
            ),
            _block(
                "equation_interline",
                {"math_content": "z = 1", "math_type": "latex"},
            ),
            _block(
                "table",
                {
                    "html": "<table><tr><td>A</td></tr></table>",
                    "table_caption": [_text("Table caption")],
                },
            ),
            _block(
                "code",
                {
                    "code_caption": [_text("Code caption")],
                    "code_content": [_text("special_op = 1")],
                    "code_language": "python",
                    "code_footnote": [_text("Code note")],
                },
            ),
            _block(
                "algorithm",
                {
                    "algorithm_content": [
                        _text("step "),
                        {"type": "equation_inline", "content": "n_1 > 0"},
                    ]
                },
            ),
            _block(
                "image",
                {
                    "image_source": {"path": "images/image.png"},
                    "image_caption": [_text("Image caption")],
                },
            ),
            _block(
                "chart",
                {
                    "image_source": {"path": "images/chart.png"},
                    "chart_caption": [_text("Chart"), _text("caption")],
                },
            ),
        ],
        [],
    ]
    return markdown, payload


class _RawOutputRunner:
    execution_context = MineruExecutionContext(
        runtime=AvailableMineruRuntime(
            executable="/opt/mineru",
            version="3.4.0",
            discovery_source="configured",
        ),
        invocation=MineruInvocationSettings(),
    )

    def __init__(self, *, content_list: object) -> None:
        self.content_list = content_list

    async def run_pdf(self, source_pdf: bytes) -> MineruRawOutput:
        assert source_pdf == b"pdf"
        return MineruRawOutput(
            markdown="line one",
            content_list=self.content_list,
        )


class _OwnedTemporaryDirectory:
    def __init__(self, root: Path) -> None:
        self.root = root

    def __enter__(self) -> str:
        self.root.mkdir()
        return str(self.root)

    def __exit__(self, exc_type, exc, traceback) -> None:
        del exc_type, exc, traceback
        shutil.rmtree(self.root)


__all__ = (
    "FIXTURE_ROOT",
    "_OwnedTemporaryDirectory",
    "_RawOutputRunner",
    "_block",
    "_invocation",
    "_paired_semantics_fixture",
    "_spans",
    "_text",
)
