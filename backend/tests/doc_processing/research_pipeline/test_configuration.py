from __future__ import annotations

import pytest
from pydantic import ValidationError

from doc_processing.research_pipeline.config import ResearchLlmSettings


def test_research_retry_precedence_ignores_application_settings(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("LLM_RETRIES_AFTER_INITIAL=4\nDATABASE_URL=invalid\n")
    monkeypatch.setenv("LLM_SECRET_ENCRYPTION_KEY", "invalid")
    monkeypatch.delenv("LLM_RETRIES_AFTER_INITIAL", raising=False)
    assert ResearchLlmSettings(_env_file=None).llm_retries_after_initial == 2
    assert ResearchLlmSettings(_env_file=env_file).llm_retries_after_initial == 4
    monkeypatch.setenv("LLM_RETRIES_AFTER_INITIAL", "5")
    assert ResearchLlmSettings(_env_file=env_file).llm_retries_after_initial == 5
    assert (
        ResearchLlmSettings(
            llm_retries_after_initial=0, _env_file=env_file
        ).llm_retries_after_initial
        == 0
    )


@pytest.mark.parametrize("value", ["-1", "11", "invalid"])
def test_research_rejects_invalid_retry_environment(value, monkeypatch):
    monkeypatch.setenv("LLM_RETRIES_AFTER_INITIAL", value)
    with pytest.raises(ValidationError):
        ResearchLlmSettings(_env_file=None)


@pytest.mark.parametrize("runner", ["run_llm_inference", "run_llm_reference_audit"])
def test_research_cli_retry_override_allows_offline_run_with_invalid_environment(
    runner, tmp_path
):
    import subprocess
    import sys

    from doc_processing.research_pipeline.workspace import DEFAULT_DATA_ROOT
    from tests.safety import sanitized_subprocess_env

    prompt = tmp_path / "prompt.md"
    prompt.write_text("Fixture prompt")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            f"doc_processing.research_pipeline.s04_llm_inference.{runner}",
            str(tmp_path),
            "--prompt",
            str(prompt),
            "--dry-run",
            "--llm-retries-after-initial",
            "0",
        ],
        cwd=DEFAULT_DATA_ROOT.parent / "backend",
        env=sanitized_subprocess_env(
            {
                "LLM_RETRIES_AFTER_INITIAL": "invalid",
                "LLM_SECRET_ENCRYPTION_KEY": "invalid",
            }
        ),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
