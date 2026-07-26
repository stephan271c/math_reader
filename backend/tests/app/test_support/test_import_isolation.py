from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import textwrap

from tests.safety import sanitized_subprocess_env


_BACKEND_ROOT = Path(__file__).resolve().parents[3]


def _run_isolated_import(script: str) -> None:
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script)],
        cwd=_BACKEND_ROOT,
        capture_output=True,
        env=sanitized_subprocess_env(),
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def _run_isolated_pytest(node_id: str) -> None:
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", node_id],
        cwd=_BACKEND_ROOT,
        capture_output=True,
        env=sanitized_subprocess_env(),
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, (
        f"Isolated pytest failed for {node_id}.\n"
        f"stdout:\n{result.stdout}\n"
        f"stderr:\n{result.stderr}"
    )


def test_app_conftest_import_does_not_load_fixture_runtime_dependencies() -> None:
    _run_isolated_import(
        """
        import sys

        import tests.app.conftest

        app_modules = {
            name for name in sys.modules if name == "app" or name.startswith("app.")
        }
        assert not app_modules, f"Unexpected app modules loaded: {app_modules}"

        forbidden_runtime_modules = {
            "pymupdf",
            "sentence_transformers",
            "transformers",
            "torch",
        }
        loaded = forbidden_runtime_modules.intersection(sys.modules)
        assert not loaded, f"Unexpected modules loaded by app conftest: {loaded}"
        """
    )


def test_app_main_import_does_not_load_embedding_runtime() -> None:
    _run_isolated_import(
        """
        import sys

        from app.main import app

        assert app.title
        assert "sentence_transformers" not in sys.modules
        """
    )


def test_mentioned_statement_replay_passes_in_fresh_process() -> None:
    _run_isolated_pytest(
        "tests/app/chat/context/test_chat_context_rendering.py::"
        "test_mentioned_statement_replay_preserves_exact_historical_content"
    )


def test_selection_debug_metrics_passes_in_fresh_process() -> None:
    _run_isolated_pytest(
        "tests/app/chat/runs/test_chat_run_service_new_run.py::"
        "test_prepare_new_run_logs_and_strips_selection_debug_metrics"
    )
