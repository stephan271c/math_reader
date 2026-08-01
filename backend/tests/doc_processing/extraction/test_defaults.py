from pathlib import Path

from doc_processing.extraction.contracts import (
    DEFAULT_EXTRACTION_PROMPT_FILE,
    ExtractionConfig,
)


BACKEND_ROOT = Path(__file__).resolve().parents[3]


def test_default_prompt_is_owned_by_extraction_package() -> None:
    expected = BACKEND_ROOT / "doc_processing" / "prompts" / "extract_statements.md"

    assert DEFAULT_EXTRACTION_PROMPT_FILE == expected
    assert ExtractionConfig().prompt_file == expected
