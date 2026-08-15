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


def test_app_main_import_does_not_load_wikipedia_zim_worker_modules() -> None:
    _run_isolated_import(
        """
        import sys

        from app.main import app

        assert app.title
        forbidden = {
            "app.external_sources.wikipedia_sync",
            "app.external_sources.wikipedia_update",
            "app.external_sources.wikipedia_zim",
            "libzim",
            "libzim.reader",
            "libzim.search",
        }
        loaded = forbidden.intersection(sys.modules)
        assert not loaded, f"API import loaded Wikipedia worker modules: {loaded}"
        """
    )
