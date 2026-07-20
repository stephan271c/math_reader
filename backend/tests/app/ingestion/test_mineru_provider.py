from __future__ import annotations

import builtins
import json
from pathlib import Path
import shutil
from uuid import uuid4

import pytest

from app.core.config import Settings
from app.ingestion.ocr import DocumentOcrService
from app.ingestion.ocr_providers.composition import build_boot_ocr_provider
from app.ingestion.ocr_providers.contracts import OcrProviderUnavailableError
import app.ingestion.ocr_providers.mineru as mineru_module
from app.ingestion.ocr_providers.mineru import (
    MineruProvider,
    normalize_mineru_output,
)
import app.ingestion.ocr_providers.mineru_runtime as runtime_module
from app.ingestion.ocr_providers.mineru_runtime import (
    MineruInvocationSettings,
    MineruRawOutput,
    MineruRawOutputMetadata,
    MineruRawRunner,
    MineruRuntimeError,
    capture_process_mineru_readiness,
)
from app.settings.ocr import (
    get_process_boot_ocr_preference,
    MineruOcrPreference,
    MineruRuntimeStatus,
    OCR_BOOT_PREFERENCE_ENV,
    serialize_ocr_boot_preference,
)
from doc_processing.matching.text_spans import find_strict_full_text_span
from tests.app.observability.persistence_fakes import BrokenSessionFactory


FIXTURE_ROOT = Path(__file__).parents[2] / "fixtures" / "mineru"


def _metadata() -> MineruRawOutputMetadata:
    return MineruRawOutputMetadata(
        provider="mineru",
        version="3.4.0",
        method="auto",
        backend="hybrid-engine",
        effort="medium",
        content_list_version="v2",
    )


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


def test_v2_maps_paired_markdown_semantics_and_preserves_canonical_shape() -> None:
    markdown, payload = _paired_semantics_fixture()

    result = normalize_mineru_output(
        markdown=markdown,
        content_list=payload,
        metadata=_metadata(),
    )

    assert result.markdown == markdown.replace(
        "![](images/image.png)  \n", "\n"
    ).replace("![](./images/chart.png)\n", "\n")
    assert result.blocks[1] == []
    assert [block["index"] for block in result.blocks[0]] == list(range(15))
    assert [
        (block["label"], block["native_label"], block["content"])
        for block in result.blocks[0]
    ] == [
        ("text", "title", "# Title"),
        (
            "text",
            "paragraph",
            "left $x_y$ and [source](https://example.test)",
        ),
        ("text", "list", "\\- first\\_name\\*  \nsecond"),
        ("text", "index", "reference one\n\nreference two"),
        ("formula", "equation_interline", "$$\nz = 1\n$$"),
        ("text", "table_caption", "Table caption"),
        ("table", "table", "<table><tr><td>A</td></tr></table>"),
        ("text", "code_caption", "Code caption"),
        ("text", "code", "```python\nspecial_op = 1\n```"),
        ("text", "code_footnote", "Code note"),
        (
            "text",
            "algorithm",
            '<div class="mineru-algorithm" '
            'style="white-space: pre-wrap; font-family:monospace;">\n'
            "step $n_1 &gt; 0$\n</div>",
        ),
        ("image", "image", None),
        ("text", "image_caption", "Image caption"),
        ("image", "chart", None),
        ("text", "chart_caption", "Chart  \ncaption"),
    ]
    assert result.blocks[0][0]["bbox_2d"] == [11, 21, 301, 61]
    assert result.blocks[0][0]["polygon"] == [
        [11, 21],
        [301, 21],
        [301, 61],
        [11, 61],
    ]

    cursor = 0
    for page in result.blocks:
        for block in page:
            content = block["content"]
            if content is None:
                continue
            span = find_strict_full_text_span(result.markdown, content, start_at=cursor)
            assert span is not None
            cursor = span[1]


def test_normalization_removes_only_temporary_image_lines_and_nuls() -> None:
    markdown = (
        "before\x00\r\n"
        "![](images/temp.png)\r\n"
        "[kept](images/not-image-only.png)\r\n"
        "![](https://example.test/image.png)\r\n"
        "inline ![](images/inline.png) stays\r\n"
        "after\r\n"
    )
    payload = [
        [
            _block(
                "paragraph",
                _spans("paragraph_content", _text("before\x00")),
            ),
            _block(
                "paragraph",
                _spans("paragraph_content", _text("after")),
            ),
        ]
    ]

    result = normalize_mineru_output(
        markdown=markdown,
        content_list=payload,
        metadata=_metadata(),
    )

    assert "\x00" not in result.markdown
    assert "![](images/temp.png)" not in result.markdown
    assert "[kept](images/not-image-only.png)\r\n" in result.markdown
    assert "![](https://example.test/image.png)\r\n" in result.markdown
    assert "inline ![](images/inline.png) stays\r\n" in result.markdown
    assert result.blocks[0][0]["content"] == "before"


@pytest.mark.parametrize(
    "native_label",
    ["page_header", "page_footer", "page_number", "page_aside_text", "page_footnote"],
)
def test_known_decorations_are_discarded_by_explicit_policy(
    native_label: str,
) -> None:
    result = normalize_mineru_output(
        markdown="body",
        content_list=[
            [
                _block(native_label, {"opaque_provider_fields": []}),
                _block(
                    "paragraph",
                    _spans("paragraph_content", _text("body")),
                ),
            ]
        ],
        metadata=_metadata(),
    )

    assert [block["native_label"] for block in result.blocks[0]] == ["paragraph"]


def test_unknown_v2_block_type_fails_with_source_context() -> None:
    with pytest.raises(
        MineruRuntimeError,
        match=r"block \[0\]\[0\]\.type has unsupported value: 'future_block'",
    ):
        normalize_mineru_output(
            markdown="body",
            content_list=[[_block("future_block", {})]],
            metadata=_metadata(),
        )


def test_unknown_v2_span_type_fails_with_span_context() -> None:
    with pytest.raises(
        MineruRuntimeError,
        match=r"paragraph_content\[0\]\.type has unsupported value: 'future_token'",
    ):
        normalize_mineru_output(
            markdown="body",
            content_list=[
                [
                    _block(
                        "paragraph",
                        _spans(
                            "paragraph_content",
                            {"type": "future_token", "content": "body"},
                        ),
                    )
                ]
            ],
            metadata=_metadata(),
        )


def test_unknown_nested_span_type_fails_even_when_hyperlink_parent_is_blank() -> None:
    with pytest.raises(MineruRuntimeError, match=r"children\[0\].*future_span"):
        normalize_mineru_output(
            markdown="kept",
            content_list=[
                [
                    _block(
                        "paragraph",
                        _spans(
                            "paragraph_content",
                            {
                                "type": "hyperlink",
                                "content": "",
                                "url": "https://example.test",
                                "children": [
                                    {"type": "future_span", "content": "kept"}
                                ],
                            },
                        ),
                    )
                ]
            ],
            metadata=_metadata(),
        )


def test_unalignable_text_fails_with_safe_bounded_source_context() -> None:
    missing = "private-host-detail-" + ("x" * 300)

    with pytest.raises(MineruRuntimeError) as exc_info:
        normalize_mineru_output(
            markdown="unrelated Markdown",
            content_list=[
                [
                    _block(
                        "paragraph",
                        _spans("paragraph_content", _text(missing)),
                    )
                ]
            ],
            metadata=_metadata(),
        )

    message = str(exc_info.value)
    assert "content_list_version=v2" in message
    assert "page=0" in message
    assert "source_block=0" in message
    assert "native_label='paragraph'" in message
    assert "private-host-detail-" in message
    assert len(message) < 400
    assert missing not in message


def test_empty_simple_blocks_are_omitted_and_blank_pages_remain() -> None:
    payload = [
        [
            {"type": "title", "content": {"title_content": [], "level": []}},
            {
                "type": "paragraph",
                "content": {
                    "paragraph_content": [
                        {"type": "equation_inline", "content": ""},
                        {
                            "type": "hyperlink",
                            "content": "",
                            "url": "https://unused.test",
                        },
                    ]
                },
            },
            {
                "type": "list",
                "content": {
                    "list_type": [],
                    "list_items": [
                        {"item_type": "text", "item_content": [_text("   ")]}
                    ],
                },
            },
            {
                "type": "index",
                "content": {"list_type": [], "list_items": []},
            },
        ],
        [],
        [_block("paragraph", _spans("paragraph_content", _text("kept")))],
    ]

    result = normalize_mineru_output(
        markdown="kept",
        content_list=payload,
        metadata=_metadata(),
    )

    assert len(result.blocks) == 3
    assert result.blocks[:2] == [[], []]
    assert len(result.blocks[2]) == 1
    assert result.blocks[2][0]["index"] == 0
    assert result.blocks[2][0]["content"] == "kept"


@pytest.mark.parametrize(
    ("native_label", "content"),
    [
        ("code", {"code_content": [], "code_language": []}),
        ("algorithm", {"algorithm_content": []}),
        ("table", {"html": "   "}),
    ],
)
def test_fully_empty_compound_blocks_do_not_require_geometry(
    native_label: str,
    content: dict[str, object],
) -> None:
    result = normalize_mineru_output(
        markdown="unrelated Markdown remains valid",
        content_list=[[{"type": native_label, "content": content}]],
        metadata=_metadata(),
    )

    assert result.blocks == [[]]


@pytest.mark.parametrize(
    ("block", "markdown", "expected_labels"),
    [
        (
            _block(
                "code",
                {
                    "code_caption": [_text("Code caption")],
                    "code_content": [],
                    "code_footnote": [_text("Code note")],
                    "code_language": [],
                },
            ),
            "Code caption\n\nCode note",
            ["code_caption", "code_footnote"],
        ),
        (
            _block(
                "algorithm",
                {
                    "algorithm_caption": [_text("Algorithm caption")],
                    "algorithm_content": [],
                    "algorithm_footnote": [_text("Algorithm note")],
                },
            ),
            "Algorithm caption\n\nAlgorithm note",
            ["algorithm_caption", "algorithm_footnote"],
        ),
        (
            _block(
                "table",
                {
                    "table_caption": [_text("Table caption")],
                    "html": "\t",
                    "table_footnote": [_text("Table note")],
                },
            ),
            "Table caption\n\nTable note",
            ["table_caption", "table_footnote"],
        ),
    ],
)
def test_empty_compound_body_preserves_nonempty_caption_and_footnote(
    block: dict[str, object],
    markdown: str,
    expected_labels: list[str],
) -> None:
    result = normalize_mineru_output(
        markdown=markdown,
        content_list=[[block]],
        metadata=_metadata(),
    )

    assert [item["native_label"] for item in result.blocks[0]] == expected_labels
    assert [item["index"] for item in result.blocks[0]] == [0, 1]


@pytest.mark.parametrize(
    ("markdown", "expected_labels"),
    [
        (
            "Caption\n\n<table><tr><td>Body</td></tr></table>",
            ["table_caption", "table"],
        ),
        (
            "<table><tr><td>Body</td></tr></table>\n\nCaption",
            ["table", "table_caption"],
        ),
    ],
)
def test_table_members_follow_markdown_order(
    markdown: str,
    expected_labels: list[str],
) -> None:
    result = normalize_mineru_output(
        markdown=markdown,
        content_list=[
            [
                _block(
                    "table",
                    {
                        "html": "<table><tr><td>Body</td></tr></table>",
                        "table_caption": [_text("Caption")],
                    },
                )
            ]
        ],
        metadata=_metadata(),
    )

    assert [block["native_label"] for block in result.blocks[0]] == expected_labels


def test_split_table_caption_members_can_surround_the_html_body() -> None:
    markdown = "Running header\n\n<table>body</table>\n\nTable 4 caption"
    result = normalize_mineru_output(
        markdown=markdown,
        content_list=[
            [
                _block(
                    "table",
                    {
                        "table_caption": [
                            _text("Running header"),
                            _text("Table 4 caption"),
                        ],
                        "html": "<table>body</table>",
                    },
                )
            ]
        ],
        metadata=_metadata(),
    )

    assert [
        (block["native_label"], block["content"]) for block in result.blocks[0]
    ] == [
        ("table_caption", "Running header"),
        ("table", "<table>body</table>"),
        ("table_caption", "Table 4 caption"),
    ]


def test_compound_alignment_respects_global_and_field_local_cursors() -> None:
    result = normalize_mineru_output(
        markdown="repeat\n\n<table>body</table>\n\nrepeat\n\nrepeat",
        content_list=[
            [
                _block("paragraph", _spans("paragraph_content", _text("repeat"))),
                _block(
                    "table",
                    {
                        "table_caption": [_text("repeat"), _text("repeat")],
                        "html": "<table>body</table>",
                    },
                ),
            ]
        ],
        metadata=_metadata(),
    )

    assert [block["native_label"] for block in result.blocks[0]] == [
        "paragraph",
        "table",
        "table_caption",
    ]
    assert result.blocks[0][2]["content"] == "repeat\n\nrepeat"


def test_overlapping_compound_members_fail_with_member_context() -> None:
    with pytest.raises(MineruRuntimeError) as exc_info:
        normalize_mineru_output(
            markdown="same\n\nsame",
            content_list=[
                [
                    _block(
                        "table",
                        {"html": "same", "table_caption": [_text("same")]},
                    )
                ]
            ],
            metadata=_metadata(),
        )

    message = str(exc_info.value)
    assert "overlapped" in message
    assert "page=0" in message
    assert "source_block=0" in message
    assert "table_caption" in message
    assert ".html" in message


def test_missing_compound_member_fails_with_bounded_member_context() -> None:
    missing = "missing-caption-" + "x" * 300
    with pytest.raises(MineruRuntimeError) as exc_info:
        normalize_mineru_output(
            markdown="<table>body</table>",
            content_list=[
                [
                    _block(
                        "table",
                        {
                            "html": "<table>body</table>",
                            "table_caption": [_text(missing)],
                        },
                    )
                ]
            ],
            metadata=_metadata(),
        )

    message = str(exc_info.value)
    assert "page=0" in message
    assert "source_block=0" in message
    assert "table_caption" in message
    assert len(message) < 500
    assert missing not in message


def test_extra_provider_fields_and_unused_nested_values_are_ignored() -> None:
    result = normalize_mineru_output(
        markdown="body",
        content_list=[
            [
                {
                    **_block(
                        "paragraph",
                        {"paragraph_content": [_text("body")], "unused": []},
                    ),
                    "anchor": [],
                    "future": True,
                }
            ]
        ],
        metadata=_metadata(),
    )

    assert result.blocks[0][0]["content"] == "body"


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ([], "at least one page"),
        ([[{"type": "paragraph"}]], "malformed shape"),
        (
            [
                [
                    {
                        **_block(
                            "paragraph",
                            _spans("paragraph_content", _text("body")),
                        ),
                        "bbox": [0, True, 10, 20],
                    }
                ]
            ],
            "four integer coordinates",
        ),
    ],
)
def test_v2_rejects_malformed_used_values(payload: object, message: str) -> None:
    with pytest.raises(MineruRuntimeError, match=message):
        normalize_mineru_output(
            markdown="body",
            content_list=payload,
            metadata=_metadata(),
        )


def test_non_v2_metadata_is_rejected_without_translation() -> None:
    metadata = object.__new__(MineruRawOutputMetadata)
    object.__setattr__(metadata, "provider", "mineru")
    object.__setattr__(metadata, "version", "3.4.0")
    object.__setattr__(metadata, "method", "auto")
    object.__setattr__(metadata, "backend", "hybrid-engine")
    object.__setattr__(metadata, "effort", "medium")
    object.__setattr__(metadata, "content_list_version", "v1")

    with pytest.raises(MineruRuntimeError, match="unsupported.*'v1'"):
        normalize_mineru_output(
            markdown="body",
            content_list=[],
            metadata=metadata,
        )


class _RawOutputRunner:
    readiness = MineruRuntimeStatus(
        available=True,
        executable="/opt/mineru",
        version="3.4.0",
        discovery_source="configured",
        reason=None,
    )
    invocation = MineruInvocationSettings()

    def __init__(self, *, content_list: object) -> None:
        self.content_list = content_list

    async def run_pdf(self, source_pdf: bytes) -> MineruRawOutput:
        assert source_pdf == b"pdf"
        return MineruRawOutput(
            markdown="line one",
            content_list=self.content_list,
            metadata=_metadata(),
        )


async def test_unavailable_provider_defers_stable_failure_to_readiness_boundary() -> (
    None
):
    readiness = MineruRuntimeStatus(
        available=False,
        executable=None,
        version=None,
        discovery_source="path",
        reason="MinerU executable was not found on PATH.",
    )
    provider = MineruProvider(readiness, runner=None)

    assert provider.identity.observability_fields() == {"ocr_provider": "mineru"}
    assert provider.runtime_observability_payload(verify_generation=True) == {
        "ocr_method": "auto",
        "ocr_backend": "hybrid-engine",
        "ocr_effort": "medium",
        "verify_generation": True,
    }
    with pytest.raises(
        OcrProviderUnavailableError,
        match="MinerU executable was not found on PATH",
    ):
        await provider.ensure_ready()
    with pytest.raises(OcrProviderUnavailableError):
        await provider.parse_pdf(b"must not run")


def test_provider_rejects_runner_with_different_captured_readiness() -> None:
    runner = _RawOutputRunner(content_list=[])
    conflicting_readiness = MineruRuntimeStatus(
        available=True,
        executable=runner.readiness.executable,
        version="9.9.9",
        discovery_source=runner.readiness.discovery_source,
        reason=None,
    )

    with pytest.raises(ValueError, match="readiness must match its raw runner"):
        MineruProvider(conflicting_readiness, runner=runner)


def _capture_service_stage_records(
    monkeypatch: pytest.MonkeyPatch,
) -> list[object]:
    records: list[object] = []

    class _ObservabilityService:
        def __init__(self, *args: object, **kwargs: object) -> None:
            del args, kwargs

        async def record_event_record(self, record: object) -> None:
            records.append(record)

    monkeypatch.setattr(
        "app.observability.stage_recorder.ObservabilityService",
        _ObservabilityService,
    )
    return records


async def test_unavailable_provider_fails_through_service_runtime_recorder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    readiness = MineruRuntimeStatus(
        available=False,
        executable=None,
        version=None,
        discovery_source="path",
        reason="MinerU executable was not found on PATH.",
    )
    provider = MineruProvider(readiness, runner=None)
    service = DocumentOcrService(
        BrokenSessionFactory(),
        settings=Settings(_env_file=None),
        provider=provider,
    )
    records = _capture_service_stage_records(monkeypatch)
    recorder = service._stage_recorder(uuid4(), None)

    with pytest.raises(OcrProviderUnavailableError) as exc_info:
        await service._ensure_runtime_observed(recorder)

    assert str(exc_info.value) == (
        "MinerU OCR execution is unavailable: MinerU executable was not found on PATH."
    )
    assert [record.event_type for record in records] == [
        "document_pipeline.ocr.runtime_ensure.started",
        "document_pipeline.ocr.runtime_ensure.failed",
    ]
    assert records[0].payload_json == {
        "stage": "runtime_ensure",
        "status": "started",
        "ocr_provider": "mineru",
        "ocr_method": "auto",
        "ocr_backend": "hybrid-engine",
        "ocr_effort": "medium",
        "verify_generation": True,
    }
    assert records[1].payload_json == {
        "stage": "runtime_ensure",
        "status": "failed",
        "ocr_provider": "mineru",
    }
    assert records[1].error_type == "OcrProviderUnavailableError"


async def test_ready_provider_reaches_parse_through_service_runtime_recorder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = _RawOutputRunner(
        content_list=[
            [_block("paragraph", _spans("paragraph_content", _text("line one")))]
        ],
    )
    provider = MineruProvider(runner.readiness, runner=runner)
    service = DocumentOcrService(
        BrokenSessionFactory(),
        settings=Settings(_env_file=None),
        provider=provider,
    )
    records = _capture_service_stage_records(monkeypatch)
    recorder = service._stage_recorder(uuid4(), None)

    await service._ensure_runtime_observed(recorder)
    result = await service._parse_document_observed(b"pdf", recorder)

    assert result.markdown == "line one"
    assert [record.event_type for record in records] == [
        "document_pipeline.ocr.runtime_ensure.started",
        "document_pipeline.ocr.runtime_ensure.ready",
        "document_pipeline.ocr.parse.started",
        "document_pipeline.ocr.parse.succeeded",
    ]
    assert all(record.payload_json["ocr_provider"] == "mineru" for record in records)
    assert all(
        record.payload_json["ocr_provider_version"] == "3.4.0" for record in records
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


async def test_runner_returns_data_before_temporary_outputs_are_cleaned(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    job_root = tmp_path / "provider-owned-job"
    selected_paths: tuple[Path, Path] | None = None
    real_normalize = mineru_module.normalize_mineru_output

    monkeypatch.setattr(
        runtime_module,
        "TemporaryDirectory",
        lambda **kwargs: _OwnedTemporaryDirectory(job_root),
    )

    async def fake_run(argv: tuple[str, ...], **kwargs):
        nonlocal selected_paths
        del kwargs
        output_root = Path(argv[argv.index("-o") + 1])
        nested = output_root / "source" / "auto"
        nested.mkdir(parents=True)
        markdown_path = nested / "source.md"
        content_list_path = nested / "source_content_list_v2.json"
        markdown_path.write_text("line one", encoding="utf-8")
        content_list_path.write_text(
            json.dumps(
                [
                    [
                        _block(
                            "paragraph",
                            _spans("paragraph_content", _text("line one")),
                        )
                    ]
                ]
            ),
            encoding="utf-8",
        )
        selected_paths = (markdown_path, content_list_path)
        return runtime_module._CommandResult(0, "")

    def checked_normalize(**kwargs):
        assert selected_paths is not None
        assert not job_root.exists()
        assert all(not path.exists() for path in selected_paths)
        return real_normalize(**kwargs)

    monkeypatch.setattr(runtime_module, "_run_process", fake_run)
    monkeypatch.setattr(mineru_module, "normalize_mineru_output", checked_normalize)
    readiness = MineruRuntimeStatus(
        available=True,
        executable="/opt/mineru",
        version="3.4.0",
        discovery_source="configured",
        reason=None,
    )

    result = await MineruProvider(
        readiness,
        runner=MineruRawRunner(readiness, settings=Settings(_env_file=None)),
    ).parse_pdf(b"pdf")

    assert result.markdown == "line one"
    assert selected_paths is not None
    assert not job_root.exists()
    assert all(not path.exists() for path in selected_paths)


async def test_provider_normalizes_runner_output_and_carries_metadata() -> None:
    runner = _RawOutputRunner(
        content_list=(
            [
                [
                    _block(
                        "paragraph",
                        _spans("paragraph_content", _text("line one")),
                    )
                ]
            ]
        ),
    )
    provider = MineruProvider(runner.readiness, runner=runner)

    result = await provider.parse_pdf(b"pdf")

    assert provider.identity.observability_fields() == {
        "ocr_provider": "mineru",
        "ocr_provider_version": "3.4.0",
    }
    assert result.provider_name == "mineru"
    assert result.provider_version == "3.4.0"
    assert result.provider_metadata.observability_fields() == {
        "ocr_method": "auto",
        "ocr_backend": "hybrid-engine",
        "ocr_effort": "medium",
        "ocr_content_list_version": "v2",
    }
    assert result.summary_payload() == {
        "markdown_char_count": 8,
        "page_count": 1,
        "block_count": 1,
        "ocr_method": "auto",
        "ocr_backend": "hybrid-engine",
        "ocr_effort": "medium",
        "ocr_content_list_version": "v2",
    }


@pytest.mark.parametrize(
    ("fixture_name", "expected_pages", "expected_native_labels"),
    [
        (
            "hybrid_text",
            18,
            {
                "title",
                "paragraph",
                "equation_interline",
                "list",
                "table_caption",
                "table",
            },
        ),
        (
            "scanned_ocr",
            44,
            {
                "paragraph",
                "code",
                "chart",
                "chart_caption",
                "algorithm",
                "image",
                "image_caption",
            },
        ),
        ("documented_hyperlink", 1, {"paragraph"}),
        (
            "scanned_html_before_caption",
            1,
            {"table_caption", "table"},
        ),
    ],
)
def test_compact_real_mineru_v2_fixture_is_admitted(
    fixture_name: str,
    expected_pages: int,
    expected_native_labels: set[str],
) -> None:
    markdown = (FIXTURE_ROOT / f"{fixture_name}.md").read_text(encoding="utf-8")
    payload = json.loads(
        (FIXTURE_ROOT / f"{fixture_name}_content_list_v2.json").read_text(
            encoding="utf-8"
        )
    )

    result = normalize_mineru_output(
        markdown=markdown,
        content_list=payload,
        metadata=_metadata(),
    )

    assert len(result.blocks) == expected_pages
    assert expected_native_labels <= {
        block["native_label"] for page in result.blocks for block in page
    }
    cursor = 0
    for page in result.blocks:
        for block in page:
            content = block["content"]
            if content is not None:
                span = find_strict_full_text_span(
                    result.markdown,
                    content,
                    start_at=cursor,
                )
                assert span is not None
                cursor = span[1]


def test_real_hybrid_fixture_preserves_exact_markdown_blocks_and_geometry() -> None:
    markdown = (FIXTURE_ROOT / "hybrid_text.md").read_text(encoding="utf-8")
    payload = json.loads(
        (FIXTURE_ROOT / "hybrid_text_content_list_v2.json").read_text(encoding="utf-8")
    )
    result = normalize_mineru_output(
        markdown=markdown,
        content_list=payload,
        metadata=_metadata(),
    )
    image_line = "![](images/7a0712fa5e06e4b5eeb0dc94070ca6943256a73fe20284f4c2bc14c366c306f3.jpg)  \n"
    equation = (
        "$$\n"
        "\\hat {A} _ {i} = \\frac {r (x , y _ {i}) - \\mathrm{mean} "
        "(\\{r (x , y _ {j}) \\} _ {j = 1} ^ {G})}{\\mathrm{std} "
        "(\\{r (x , y _ {j}) \\} _ {j = 1} ^ {G})}\\tag{1}\n"
        "$$"
    )
    reference = (
        "Lang Feng, Zhenghai Xue, Tingcong Liu, and Bo An. Group-in-group "
        "policy optimization for llm agent training, 2025. URL "
        "https://arxiv.org/abs/2012.40084."
    )
    caption = "Table 9: Training hyperparameters for Qwen2.5-Math-1.5B (Dr. GRPO)."
    table = (
        "<table><tr><td>Hyperparameter</td><td>Value</td></tr><tr><td>RL "
        "Algorithm</td><td>Dr. GRPO</td></tr><tr><td>Learning Rate</td><td> "
        "$5 \\times 10^{-6}$ </td></tr><tr><td>Train Batch "
        "Size</td><td>128</td></tr><tr><td>Group Size "
        "(G)</td><td>8</td></tr><tr><td>Max Response "
        "Length</td><td>3072</td></tr><tr><td>KL "
        "Coefficient</td><td>0</td></tr><tr><td>Clip Range "
        "(ε)</td><td>0.2</td></tr><tr><td>Epochs</td><td>8</td></tr></table>"
    )

    assert result.markdown == markdown.replace(image_line, "\n")
    assert image_line.strip() not in result.markdown
    assert result.blocks[1] == []
    assert result.blocks[13] == []
    assert result.blocks[15] == []
    assert [
        (
            page_index,
            block["index"],
            block["label"],
            block["native_label"],
            block["bbox_2d"],
            block["polygon"],
            block["content"],
        )
        for page_index, page in enumerate(result.blocks)
        for block in page
    ] == [
        (
            0,
            0,
            "text",
            "title",
            [119, 119, 875, 169],
            [[119, 119], [875, 119], [875, 169], [119, 169]],
            "# IS ONE LAYER ENOUGH? TRAINING A SINGLE TRANSFORMERLAYER CAN MATCH "
            "FULL-PARAMETER RL TRAINING",
        ),
        (
            2,
            0,
            "text",
            "paragraph",
            [112, 415, 380, 430],
            [[112, 415], [380, 415], [380, 430], [112, 430]],
            "In summary, our main contributions are:",
        ),
        (
            2,
            1,
            "formula",
            "equation_interline",
            [369, 773, 627, 810],
            [[369, 773], [627, 773], [627, 810], [369, 810]],
            equation,
        ),
        (
            14,
            0,
            "text",
            "list",
            [114, 678, 883, 705],
            [[114, 678], [883, 678], [883, 705], [114, 705]],
            reference,
        ),
        (
            17,
            0,
            "text",
            "table_caption",
            [372, 330, 625, 470],
            [[372, 330], [625, 330], [625, 470], [372, 470]],
            caption,
        ),
        (
            17,
            1,
            "table",
            "table",
            [372, 330, 625, 470],
            [[372, 330], [625, 330], [625, 470], [372, 470]],
            table,
        ),
    ]


def test_real_ocr_fixture_preserves_exact_visual_order_and_captions() -> None:
    markdown = (FIXTURE_ROOT / "scanned_ocr.md").read_text(encoding="utf-8")
    payload = json.loads(
        (FIXTURE_ROOT / "scanned_ocr_content_list_v2.json").read_text(encoding="utf-8")
    )
    result = normalize_mineru_output(
        markdown=markdown,
        content_list=payload,
        metadata=_metadata(),
    )
    chart_line = "![](images/cecfc47877c43d5ee72eaba49cdcddcabde4e571846c1f4de1e69c348fd1f263.jpg)  \n"
    image_line = "![](images/e55d7f837da9bf95bc9c1bb8fe93dd67bbaf3f07499265ee659a0982cb441357.jpg)  \n"

    assert result.markdown == markdown.replace(chart_line, "\n").replace(
        image_line, "\n"
    )
    assert "images/" not in result.markdown
    assert result.blocks[0] == []
    assert result.blocks[42] == []
    assert [
        (
            page_index,
            block["index"],
            block["label"],
            block["native_label"],
            block["bbox_2d"],
            block["polygon"],
            block["content"],
        )
        for page_index, page in enumerate(result.blocks)
        for block in page
        if page_index in {5, 43}
    ] == [
        (
            5,
            0,
            "text",
            "code",
            [107, 133, 468, 285],
            [[107, 133], [468, 133], [468, 285], [107, 285]],
            "```python\n"
            "s1 = select(q=pos, k=pos, op=(k==q-1)\n"
            "a1 = aggregate(s=s1, v=token)\n"
            "s2 = select(q=token, k=a1, op=(k==q),\n"
            "        special_op=(k==BOS))\n"
            "a2 = aggregate(s=s2, v=token)\n"
            "logits1 = project(inp=a2,\n"
            "            op=(inp==out),\n"
            "            special_op=(uniform selection))\n"
            "logits2 = project(op=\n"
            "7. prediction = softmax(logits1+\n"
            "        logits2)\n"
            "```",
        ),
        (
            5,
            1,
            "image",
            "chart",
            [88, 299, 209, 361],
            [[88, 299], [209, 299], [209, 361], [88, 361]],
            None,
        ),
        (
            5,
            2,
            "text",
            "chart_caption",
            [88, 299, 209, 361],
            [[88, 299], [209, 299], [209, 361], [88, 361]],
            "(a) k==q-1",
        ),
        (
            43,
            0,
            "image",
            "image",
            [93, 85, 885, 607],
            [[93, 85], [885, 85], [885, 607], [93, 607]],
            None,
        ),
        (
            43,
            1,
            "text",
            "image_caption",
            [93, 85, 885, 607],
            [[93, 85], [885, 85], [885, 607], [93, 607]],
            "Figure 15. Heatmaps supporting the program for unique\\_copy model. "
            "Heatmaps are only rounded, not replaced with primitives.",
        ),
    ]


def test_real_ocr_table_fixture_follows_html_before_caption_order() -> None:
    markdown = (FIXTURE_ROOT / "scanned_html_before_caption.md").read_text(
        encoding="utf-8"
    )
    payload = json.loads(
        (FIXTURE_ROOT / "scanned_html_before_caption_content_list_v2.json").read_text(
            encoding="utf-8"
        )
    )

    result = normalize_mineru_output(
        markdown=markdown,
        content_list=payload,
        metadata=_metadata(),
    )

    assert [
        (block["index"], block["label"], block["native_label"])
        for block in result.blocks[0]
    ] == [
        (0, "text", "table_caption"),
        (1, "table", "table"),
        (2, "text", "table_caption"),
    ]
    assert result.blocks[0][0]["content"] == (
        "Discovering Interpretable Algorithms by Decompiling Transformers to RASP"
    )
    assert result.blocks[0][1]["content"].startswith("<table>")
    assert result.blocks[0][2]["content"].startswith(
        "Table 4. Our library of primitives for A, b."
    )
    assert all(block["bbox_2d"] == [86, 74, 893, 566] for block in result.blocks[0])


def test_documented_hyperlink_pair_preserves_exact_markdown_spelling() -> None:
    markdown = (FIXTURE_ROOT / "documented_hyperlink.md").read_text(encoding="utf-8")
    payload = json.loads(
        (FIXTURE_ROOT / "documented_hyperlink_content_list_v2.json").read_text(
            encoding="utf-8"
        )
    )

    result = normalize_mineru_output(
        markdown=markdown,
        content_list=payload,
        metadata=_metadata(),
    )

    assert result.markdown == "See [MinerU](https://github.com/opendatalab/MinerU).\n"
    assert result.blocks == [
        [
            {
                "index": 0,
                "label": "text",
                "native_label": "paragraph",
                "bbox_2d": [100, 200, 700, 240],
                "polygon": [
                    [100, 200],
                    [700, 200],
                    [700, 240],
                    [100, 240],
                ],
                "content": "See [MinerU](https://github.com/opendatalab/MinerU).",
            }
        ]
    ]


@pytest.mark.parametrize(
    ("preference", "readiness"),
    [
        (
            MineruOcrPreference(
                provider="mineru",
                mineru_executable="/opt/mineru",
            ),
            MineruRuntimeStatus(
                available=True,
                executable="/opt/mineru",
                version="3.4.0",
                discovery_source="configured",
                reason=None,
            ),
        ),
        (
            MineruOcrPreference(provider="mineru", mineru_executable=None),
            MineruRuntimeStatus(
                available=True,
                executable="/usr/local/bin/mineru",
                version="3.4.0",
                discovery_source="path",
                reason=None,
            ),
        ),
    ],
    ids=("configured", "path"),
)
async def test_ready_mineru_composition_does_not_import_glm(
    monkeypatch: pytest.MonkeyPatch,
    preference: MineruOcrPreference,
    readiness: MineruRuntimeStatus,
) -> None:
    class _Resolver:
        async def resolve(self, selected_preference):
            assert selected_preference == preference
            return readiness

    await capture_process_mineru_readiness(preference, resolver=_Resolver())
    real_import = builtins.__import__

    def guarded_import(name: str, *args: object, **kwargs: object):
        if name == "app.ingestion.ocr_providers.glm":
            pytest.fail("MinerU composition imported the GLM provider")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    monkeypatch.setenv(
        OCR_BOOT_PREFERENCE_ENV,
        serialize_ocr_boot_preference(preference),
    )
    get_process_boot_ocr_preference.cache_clear()

    try:
        provider = build_boot_ocr_provider(Settings(_env_file=None))
    finally:
        get_process_boot_ocr_preference.cache_clear()

    assert isinstance(provider, MineruProvider)
    assert provider.identity.version == readiness.version
