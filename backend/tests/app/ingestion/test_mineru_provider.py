from __future__ import annotations

import builtins
from contextlib import asynccontextmanager
import json
from pathlib import Path

import pytest

from app.core.config import Settings
from app.ingestion.ocr_providers.composition import build_boot_ocr_provider
from app.ingestion.ocr_providers.mineru import (
    MineruProvider,
    normalize_mineru_output,
)
from app.ingestion.ocr_providers.mineru_runtime import (
    MineruInvocationSettings,
    MineruRawOutputDescriptor,
    MineruRawOutputMetadata,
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


def _metadata(version: str = "v2") -> MineruRawOutputMetadata:
    return MineruRawOutputMetadata(
        provider="mineru",
        version="3.4.0",
        method="auto",
        backend="hybrid-engine",
        effort="medium",
        content_list_version=version,
    )


def _v2_span_content(field: str, text: str) -> dict[str, object]:
    return {field: [{"type": "text", "content": text}]}


def _v2_block(native_label: str, content: object) -> dict[str, object]:
    return {
        "type": native_label,
        "content": content,
        "bbox": [10, 20, 300, 60],
    }


def _v2_list_content(*items: str) -> dict[str, object]:
    return {
        "list_items": [
            {"item_content": [{"type": "text", "content": item}]} for item in items
        ]
    }


def _v1_block(
    native_label: str,
    page_index: int,
    **fields: object,
) -> dict[str, object]:
    return {
        "type": native_label,
        "bbox": [1, 2, 30, 40],
        "page_idx": page_index,
        **fields,
    }


def test_v2_maps_supported_blocks_and_preserves_markdown_and_blank_pages() -> None:
    markdown = "Title\r\n![](images/chart.png)\r\n"
    payload = [
        [
            _v2_block("title", _v2_span_content("title_content", "Title")),
            _v2_block(
                "paragraph",
                {
                    "paragraph_content": [
                        {"type": "text", "content": "left "},
                        {"type": "equation_inline", "content": "x_y"},
                        {"type": "hyperlink", "content": " source"},
                    ]
                },
            ),
            _v2_block("list", _v2_list_content("first", "second")),
            _v2_block("index", _v2_list_content("entry")),
            _v2_block(
                "equation_interline",
                {"math_content": "z = 1", "math_type": "latex"},
            ),
            _v2_block(
                "table",
                {
                    "html": '<table><tr><td><img src="images/a.png"></td></tr></table>',
                    "table_caption": [{"type": "text", "content": "ignored"}],
                },
            ),
            _v2_block("code", _v2_span_content("code_content", "print(1)")),
            _v2_block("algorithm", _v2_span_content("algorithm_content", "step 1")),
            _v2_block("image", {}),
            _v2_block("chart", {}),
            {"type": "page_header", "content": "ignored without validation"},
            {"type": "future_block", "content": "ignored without validation"},
        ],
        [],
    ]

    result = normalize_mineru_output(
        markdown=markdown,
        content_list=payload,
        metadata=_metadata(),
    )

    assert result.markdown == markdown
    assert result.blocks[1] == []
    assert [block["index"] for block in result.blocks[0]] == list(range(10))
    assert [
        (block["label"], block["native_label"], block["content"])
        for block in result.blocks[0]
    ] == [
        ("text", "title", "Title"),
        ("text", "paragraph", "left x_y source"),
        ("text", "list", "first\nsecond"),
        ("text", "index", "entry"),
        ("formula", "equation_interline", "z = 1"),
        (
            "table",
            "table",
            '<table><tr><td><img src="images/a.png"></td></tr></table>',
        ),
        ("text", "code", "print(1)"),
        ("text", "algorithm", "step 1"),
        ("image", "image", None),
        ("image", "chart", None),
    ]
    assert result.blocks[0][0]["bbox_2d"] == [10, 20, 300, 60]
    assert result.blocks[0][0]["polygon"] == [
        [10, 20],
        [300, 20],
        [300, 60],
        [10, 60],
    ]


def test_v1_regroups_pages_and_maps_direct_fields_in_source_order() -> None:
    payload = [
        _v1_block("text", 0, text="title"),
        _v1_block("table", 0, table_body="<table></table>"),
        _v1_block("code", 2, code_body="x = 1"),
        _v1_block("list", 2, list_items=["a", "b"]),
        _v1_block("equation", 2, text="$$x$$"),
        _v1_block("chart", 2),
        {"type": "page_number", "text": "4", "page_idx": 3},
    ]

    result = normalize_mineru_output(
        markdown="unchanged",
        content_list=payload,
        metadata=_metadata("v1"),
    )

    assert len(result.blocks) == 4
    assert result.blocks[1] == []
    assert result.blocks[3] == []
    assert [
        (block["index"], block["native_label"], block["content"])
        for block in result.blocks[0]
    ] == [
        (0, "text", "title"),
        (1, "table", "<table></table>"),
    ]
    assert [
        (block["index"], block["native_label"], block["content"])
        for block in result.blocks[2]
    ] == [
        (0, "code", "x = 1"),
        (1, "list", "a\nb"),
        (2, "equation", "$$x$$"),
        (3, "chart", None),
    ]


@pytest.mark.parametrize(
    ("block", "message"),
    [
        (_v2_block("paragraph", {}), "paragraph_content"),
        (_v2_block("image", "bad"), "content must be an object"),
        (
            {
                **_v2_block("title", _v2_span_content("title_content", "x")),
                "bbox": [0, True, 10, 20],
            },
            "four integer coordinates",
        ),
        (
            {
                **_v2_block("title", _v2_span_content("title_content", "x")),
                "bbox": [10, 0, 10, 20],
            },
            "x0 < x1",
        ),
    ],
)
def test_v2_rejects_malformed_recognized_blocks(
    block: dict[str, object],
    message: str,
) -> None:
    with pytest.raises(MineruRuntimeError, match=message):
        normalize_mineru_output(
            markdown="x",
            content_list=[[block]],
            metadata=_metadata(),
        )


@pytest.mark.parametrize("page_idx", [True, -1, "0"])
def test_v1_validates_every_page_index_before_filtering(page_idx: object) -> None:
    with pytest.raises(MineruRuntimeError, match="nonnegative integer"):
        normalize_mineru_output(
            markdown="x",
            content_list=[{"type": "unknown", "page_idx": page_idx}],
            metadata=_metadata("v1"),
        )


class _DescriptorRunner:
    readiness = MineruRuntimeStatus(
        available=True,
        executable="/opt/mineru",
        version="3.4.0",
        discovery_source="configured",
        reason=None,
    )
    invocation = MineruInvocationSettings()

    def __init__(self, root: Path) -> None:
        self.root = root

    @asynccontextmanager
    async def run_pdf(self, source_pdf: bytes):
        assert source_pdf == b"pdf"
        markdown_path = self.root / "source.md"
        content_list_path = self.root / "source_content_list_v2.json"
        markdown_path.write_bytes(b"line one\r\n![](images/a.png)\r\n")
        content_list_path.write_text(
            json.dumps(
                [
                    [
                        _v2_block(
                            "paragraph",
                            _v2_span_content("paragraph_content", "line one"),
                        )
                    ]
                ]
            ),
            encoding="utf-8",
        )
        descriptor = MineruRawOutputDescriptor(
            markdown_path=markdown_path,
            content_list_path=content_list_path,
            metadata=_metadata(),
        )
        try:
            yield descriptor
        finally:
            descriptor.close()


async def test_provider_reads_selected_descriptor_and_preserves_identity(
    tmp_path: Path,
) -> None:
    provider = MineruProvider(_DescriptorRunner(tmp_path))

    result = await provider.parse_pdf(b"pdf")

    assert provider.identity.name == "mineru"
    assert provider.identity.version == "3.4.0"
    assert result.markdown == "line one\r\n![](images/a.png)\r\n"
    assert result.blocks[0][0]["content"] == "line one"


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

    def guarded_import(name: str, *args, **kwargs):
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
