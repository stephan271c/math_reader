from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = PROJECT_ROOT.parent

DATA_ROOT = WORKSPACE_ROOT / "data"
PROCESSED_DATA_ROOT = WORKSPACE_ROOT / "processed_data"
PROCESSED_OUTPUT_ROOT = WORKSPACE_ROOT / "processed_output"
REPORTS_ROOT = WORKSPACE_ROOT / "reports"
ARTIFACTS_ROOT = WORKSPACE_ROOT / "artifacts"
PROMPTS_ROOT = PROJECT_ROOT / "doc_processing" / "prompts"


def project_path(*parts: str) -> Path:
    return PROJECT_ROOT.joinpath(*parts)


def workspace_path(*parts: str) -> Path:
    return WORKSPACE_ROOT.joinpath(*parts)
