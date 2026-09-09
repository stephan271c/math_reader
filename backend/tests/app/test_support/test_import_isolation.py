from __future__ import annotations

from pathlib import Path
import subprocess
import shutil
import sys
import textwrap

import pytest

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


@pytest.mark.parametrize("entrypoint", ["app.main", "app.celery_app"])
def test_production_entrypoints_import_without_research_source(
    tmp_path: Path, entrypoint: str
) -> None:
    runtime_root = tmp_path / "runtime"
    for package in ("app", "core", "doc_processing", "host_tool_wire"):
        shutil.copytree(
            _BACKEND_ROOT / package,
            runtime_root / package,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent(f"""
            import importlib
            import importlib.util
            import pathlib
            import sys

            assert importlib.util.find_spec("research_pipeline") is None
            assert importlib.util.find_spec("doc_processing.research_pipeline") is None
            module = importlib.import_module({entrypoint!r})
            assert pathlib.Path(module.__file__).is_relative_to(pathlib.Path.cwd())
            if {entrypoint!r} == "app.main":
                assert module.app.title
            else:
                from app.document_pipeline.task_names import DOCUMENT_OCR_TASK_NAME
                assert DOCUMENT_OCR_TASK_NAME in module.celery_app.tasks
            assert not any(
                name == "research_pipeline" or name.startswith("research_pipeline.")
                for name in sys.modules
            )
        """),
        ],
        cwd=runtime_root,
        env=sanitized_subprocess_env({"PYTHONPATH": str(runtime_root)}),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
