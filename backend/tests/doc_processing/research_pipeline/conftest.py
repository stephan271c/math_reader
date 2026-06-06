from __future__ import annotations

from pathlib import Path

import pytest

from tests.doc_processing.research_pipeline.artifact_builders import (
    PaperArtifactBuilder,
)


@pytest.fixture
def paper_artifacts(tmp_path: Path) -> PaperArtifactBuilder:
    return PaperArtifactBuilder(tmp_path)
