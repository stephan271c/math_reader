from __future__ import annotations

import ast
import json
import subprocess
import sys
import textwrap
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DOC_PROCESSING_ROOT = PROJECT_ROOT / "doc_processing"
TESTS_ROOT = PROJECT_ROOT / "tests"
PIPELINE_ROOT = DOC_PROCESSING_ROOT / "research_pipeline"
LATEX_UTILS_ROOT = DOC_PROCESSING_ROOT / "latex_utils"
APP_ROOT = PROJECT_ROOT / "app"
DOCUMENT_PIPELINE_ROOT = DOC_PROCESSING_ROOT / "document_pipeline"
STATEMENT_VERIFIER_ROOT = DOC_PROCESSING_ROOT / "statement_verifier"
MOVED_STATEMENT_VERIFIER_IMPORT = (
    "doc_processing.research_pipeline.s06_analysis.statement_verifier"
)
REMOVED_SHARED_LLM_ARTIFACT_MODULES = {
    "doc_processing.llm_io.discovery",
    "doc_processing.llm_io.model_paths",
}
REMOVED_SHARED_LLM_RUNTIME_MODULES = {
    "doc_processing.llm_io.shutdown",
}
REMOVED_SHARED_TEX_SOURCE_MODULES = {
    "doc_processing.latex_utils.references.bibliography",
    "doc_processing.latex_utils.references.mentions",
    "doc_processing.latex_utils.statements.aliases",
    "doc_processing.latex_utils.statements.context",
    "doc_processing.latex_utils.statements.discovery",
    "doc_processing.latex_utils.statements.proof",
    "doc_processing.latex_utils.statements.shorthand",
    "doc_processing.latex_utils.syntax.comments",
    "doc_processing.latex_utils.syntax.definitions",
    "doc_processing.latex_utils.syntax.environments",
    "doc_processing.latex_utils.syntax.groups",
    "doc_processing.latex_utils.syntax.math_spans",
    "doc_processing.latex_utils.syntax.spans",
}
REMOVED_SHARED_REFERENCE_MENTION_MODULES = {
    "doc_processing.latex_utils.references.mention_contracts",
}
REMOVED_SHARED_REFERENCE_LINKING_MODULES = {
    "doc_processing.references.mention_resolver",
    "doc_processing.references.target_index",
}
REMOVED_SMALL_LEGACY_SHIM_MODULES = {
    "doc_processing.references.grouped_mentions",
}


def _iter_pipeline_python_files() -> list[Path]:
    return sorted(path for path in PIPELINE_ROOT.rglob("*.py") if path.is_file())


def _iter_non_research_doc_processing_python_files() -> list[Path]:
    return sorted(
        path
        for path in DOC_PROCESSING_ROOT.rglob("*.py")
        if path.is_file() and PIPELINE_ROOT not in path.parents
    )


def _iter_app_python_files() -> list[Path]:
    return sorted(path for path in APP_ROOT.rglob("*.py") if path.is_file())


def _iter_repo_python_files() -> list[Path]:
    return sorted(
        path
        for root in (DOC_PROCESSING_ROOT, TESTS_ROOT)
        for path in root.rglob("*.py")
        if path.is_file()
    )


def _iter_repo_and_app_python_files() -> list[Path]:
    return sorted(
        path
        for root in (DOC_PROCESSING_ROOT, APP_ROOT, TESTS_ROOT)
        for path in root.rglob("*.py")
        if path.is_file()
    )


def _relative_path(path: Path) -> str:
    return str(path.relative_to(PROJECT_ROOT))


def run_json_probe(code: str) -> dict[str, object]:
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        check=True,
        capture_output=True,
        text=True,
    )
    try:
        parsed = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise AssertionError(
            "probe did not emit a single JSON object\n"
            f"stdout:\n{result.stdout}\n"
            f"stderr:\n{result.stderr}"
        ) from exc
    if not isinstance(parsed, dict):
        raise AssertionError(
            "probe did not emit a single JSON object\n"
            f"stdout:\n{result.stdout}\n"
            f"stderr:\n{result.stderr}\n"
            f"parsed:\n{parsed!r}"
        )
    return parsed


def _assert_modules_unavailable(module_names: set[str]) -> None:
    ordered_module_names = sorted(module_names)
    spec_absence = run_json_probe(
        f"""
        import importlib.util
        import json

        module_names = {ordered_module_names!r}
        print(json.dumps({{
            module_name: importlib.util.find_spec(module_name) is None
            for module_name in module_names
        }}, sort_keys=True))
        """
    )

    assert spec_absence == {module_name: True for module_name in ordered_module_names}


S06_PROGRAMMATIC_AUDIT_OWNER_IMPORT = (
    "doc_processing.research_pipeline.s05_postprocess.programmatic_reference_audit"
)
RUN_VERIFY_GOLD_SET_WRAPPER = (
    PROJECT_ROOT
    / "doc_processing"
    / "research_pipeline"
    / "s06_analysis"
    / "run_verify_gold_set.py"
)
RUN_VERIFY_GOLD_SET_CLI_IMPORT = (
    "doc_processing.research_pipeline.s06_analysis.statement_verifier.cli"
)
STATEMENT_VERIFIER_MATCH_STATUS = (
    PROJECT_ROOT
    / "doc_processing"
    / "research_pipeline"
    / "s06_analysis"
    / "statement_verifier"
    / "match_status.py"
)
STATEMENT_VERIFIER_TYPES_IMPORT = (
    "doc_processing.research_pipeline.s06_analysis.statement_verifier.types"
)


def _is_allowed_absolute_pipeline_import(path: Path, module: str) -> bool:
    rel = path.relative_to(PROJECT_ROOT)
    if path == RUN_VERIFY_GOLD_SET_WRAPPER and (
        module == RUN_VERIFY_GOLD_SET_CLI_IMPORT
        or module.startswith(RUN_VERIFY_GOLD_SET_CLI_IMPORT + ".")
    ):
        return True

    if path == STATEMENT_VERIFIER_MATCH_STATUS:
        return module == STATEMENT_VERIFIER_TYPES_IMPORT + ".ThresholdConfig"

    return rel.parts[:3] == (
        "doc_processing",
        "research_pipeline",
        "s06_analysis",
    ) and (
        module == S06_PROGRAMMATIC_AUDIT_OWNER_IMPORT
        or module.startswith(S06_PROGRAMMATIC_AUDIT_OWNER_IMPORT + ".")
    )


def _is_allowed_match_status_threshold_config_import(
    path: Path, node: ast.ImportFrom
) -> bool:
    return (
        path == STATEMENT_VERIFIER_MATCH_STATUS
        and node.level == 0
        and node.module == STATEMENT_VERIFIER_TYPES_IMPORT
        and len(node.names) == 1
        and node.names[0].name == "ThresholdConfig"
    )


def _collect_forbidden_imports(
    paths: list[Path],
    forbidden_prefixes: set[str],
    *,
    allow_absolute_pipeline_imports: bool = False,
) -> list[str]:
    violations: list[str] = []

    def is_forbidden_import(name: str) -> bool:
        return any(
            name == prefix or name.startswith(prefix + ".")
            for prefix in forbidden_prefixes
        )

    for path in paths:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        rel = _relative_path(path)

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    name = alias.name
                    if is_forbidden_import(name) and not (
                        allow_absolute_pipeline_imports
                        and _is_allowed_absolute_pipeline_import(path, name)
                    ):
                        violations.append(f"{rel}:{node.lineno} import {name}")
            if isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if (
                    allow_absolute_pipeline_imports
                    and _is_allowed_match_status_threshold_config_import(path, node)
                ):
                    continue

                imported_names = {module}
                if module:
                    imported_names.update(
                        f"{module}.{alias.name}"
                        for alias in node.names
                        if alias.name != "*"
                    )

                for name in sorted(imported_names):
                    if not name:
                        continue
                    if is_forbidden_import(name) and not (
                        allow_absolute_pipeline_imports
                        and _is_allowed_absolute_pipeline_import(path, name)
                    ):
                        violations.append(
                            f"{rel}:{node.lineno} from {module} import ..."
                        )
                        break

    return violations


def test_statement_verifier_match_status_import_allowlist_is_symbol_specific(
    tmp_path, monkeypatch
) -> None:
    match_status_path = (
        tmp_path
        / "doc_processing"
        / "research_pipeline"
        / "s06_analysis"
        / "statement_verifier"
        / "match_status.py"
    )
    match_status_path.parent.mkdir(parents=True)

    monkeypatch.setattr(sys.modules[__name__], "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(
        sys.modules[__name__], "STATEMENT_VERIFIER_MATCH_STATUS", match_status_path
    )

    def collect(source: str) -> list[str]:
        match_status_path.write_text(source, encoding="utf-8")
        return _collect_forbidden_imports(
            [match_status_path],
            {"doc_processing.research_pipeline"},
            allow_absolute_pipeline_imports=True,
        )

    assert (
        collect(
            "from "
            "doc_processing.research_pipeline.s06_analysis.statement_verifier.types "
            "import ThresholdConfig\n"
        )
        == []
    )

    broad_import_violations = collect(
        "import "
        "doc_processing.research_pipeline.s06_analysis.statement_verifier.types\n"
    )
    wildcard_violations = collect(
        "from "
        "doc_processing.research_pipeline.s06_analysis.statement_verifier.types "
        "import *\n"
    )
    extra_symbol_violations = collect(
        "from "
        "doc_processing.research_pipeline.s06_analysis.statement_verifier.types "
        "import MatchResult, ThresholdConfig\n"
    )

    assert broad_import_violations
    assert wildcard_violations
    assert extra_symbol_violations


def test_legacy_document_pipeline_package_is_absent() -> None:
    assert not DOCUMENT_PIPELINE_ROOT.exists()


def test_legacy_statement_verifier_package_is_absent() -> None:
    assert not STATEMENT_VERIFIER_ROOT.exists()
    _assert_modules_unavailable({"doc_processing.statement_verifier"})


def test_markdown_splitting_does_not_expose_legacy_section_splitter() -> None:
    probe = run_json_probe(
        """
        import json

        from doc_processing.markdown import splitting

        print(json.dumps({
            "split_sections_to_chunks": hasattr(
                splitting,
                "split_sections_to_chunks",
            ),
        }, sort_keys=True))
        """
    )

    assert probe == {"split_sections_to_chunks": False}


def test_pipeline_does_not_use_absolute_research_pipeline_imports() -> None:
    violations = _collect_forbidden_imports(
        _iter_pipeline_python_files(),
        {"doc_processing.research_pipeline"},
        allow_absolute_pipeline_imports=True,
    )
    assert not violations, "Absolute pipeline imports are forbidden:\n" + "\n".join(
        violations
    )


def test_shared_doc_processing_packages_do_not_import_research_pipeline() -> None:
    violations = _collect_forbidden_imports(
        _iter_non_research_doc_processing_python_files(),
        {"doc_processing.research_pipeline"},
    )
    assert not violations, (
        "Shared doc_processing packages must not import research_pipeline:\n"
        + "\n".join(violations)
    )


def test_app_does_not_import_research_pipeline() -> None:
    violations = _collect_forbidden_imports(
        _iter_app_python_files(),
        {"doc_processing.research_pipeline"},
    )
    assert not violations, (
        "app packages must not import research_pipeline:\n" + "\n".join(violations)
    )


def test_shared_doc_processing_packages_do_not_import_moved_statement_verifier() -> (
    None
):
    violations = _collect_forbidden_imports(
        _iter_non_research_doc_processing_python_files(),
        {MOVED_STATEMENT_VERIFIER_IMPORT},
    )
    assert not violations, (
        "Shared doc_processing packages must not import statement verifier research "
        "code:\n" + "\n".join(violations)
    )


def test_app_does_not_import_moved_statement_verifier() -> None:
    violations = _collect_forbidden_imports(
        _iter_app_python_files(),
        {MOVED_STATEMENT_VERIFIER_IMPORT},
    )
    assert not violations, (
        "app packages must not import statement verifier research code:\n"
        + "\n".join(violations)
    )


def test_pipeline_does_not_bootstrap_sys_path() -> None:
    violations: list[str] = []

    for path in _iter_pipeline_python_files():
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        rel = _relative_path(path)

        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if not isinstance(func, ast.Attribute) or func.attr != "insert":
                continue
            value = func.value
            if not isinstance(value, ast.Attribute) or value.attr != "path":
                continue
            if not isinstance(value.value, ast.Name) or value.value.id != "sys":
                continue
            if path == RUN_VERIFY_GOLD_SET_WRAPPER:
                continue
            violations.append(f"{rel}:{node.lineno} sys.path.insert(...)")

    assert not violations, (
        "sys.path bootstrap is forbidden in pipeline modules:\n" + "\n".join(violations)
    )


def test_pipeline_does_not_import_legacy_tex_parser_modules() -> None:
    violations: list[str] = []
    forbidden = {
        "doc_processing.research_pipeline.s02_tex_extract.statement_parser",
        "doc_processing.research_pipeline.s02_tex_extract.reference_parser",
    }

    for path in _iter_pipeline_python_files():
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        rel = _relative_path(path)

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    name = alias.name
                    if any(
                        name == prefix or name.startswith(prefix + ".")
                        for prefix in forbidden
                    ):
                        violations.append(f"{rel}:{node.lineno} import {name}")
            if isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if any(
                    module == prefix or module.startswith(prefix + ".")
                    for prefix in forbidden
                ):
                    violations.append(f"{rel}:{node.lineno} from {module} import ...")

    assert not violations, "Legacy TeX parser imports are forbidden:\n" + "\n".join(
        violations
    )


def test_latex_utils_does_not_depend_on_pipeline_modules() -> None:
    violations: list[str] = []

    for path in sorted(LATEX_UTILS_ROOT.rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        rel = str(path.relative_to(LATEX_UTILS_ROOT.parent))

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    name = alias.name
                    if name == "doc_processing.research_pipeline" or name.startswith(
                        "doc_processing.research_pipeline."
                    ):
                        violations.append(f"{rel}:{node.lineno} import {name}")
            if isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if module == "doc_processing.research_pipeline" or module.startswith(
                    "doc_processing.research_pipeline."
                ):
                    violations.append(f"{rel}:{node.lineno} from {module} import ...")

    assert not violations, (
        "latex_utils must not depend on pipeline modules:\n" + "\n".join(violations)
    )


def test_removed_latex_utils_shim_imports_are_forbidden() -> None:
    legacy_modules = {
        "doc_processing.latex_utils.bibliography",
        "doc_processing.latex_utils.core",
        "doc_processing.latex_utils.environment_discovery",
        "doc_processing.latex_utils.grammar",
        "doc_processing.latex_utils.label_classification",
        "doc_processing.latex_utils.latex_structure",
        "doc_processing.latex_utils.reference_expansion",
        "doc_processing.latex_utils.reference_mentions",
        "doc_processing.latex_utils.reference_normalization",
        "doc_processing.latex_utils.reference_parsing",
        "doc_processing.latex_utils.reference_semantics",
        "doc_processing.latex_utils.statement_text",
        "doc_processing.latex_utils.tex_normalization",
    }
    violations = _collect_forbidden_imports(_iter_repo_python_files(), legacy_modules)

    assert not violations, (
        "Removed latex_utils shim imports are forbidden:\n" + "\n".join(violations)
    )


def test_removed_statement_verifier_imports_are_forbidden() -> None:
    violations = _collect_forbidden_imports(
        _iter_repo_python_files(),
        {"doc_processing.statement_verifier"},
    )

    assert not violations, (
        "Removed statement_verifier imports are forbidden:\n" + "\n".join(violations)
    )


def test_removed_shared_llm_artifact_imports_are_forbidden() -> None:
    violations = _collect_forbidden_imports(
        _iter_repo_python_files(),
        REMOVED_SHARED_LLM_ARTIFACT_MODULES,
    )

    assert not violations, (
        "Removed shared LLM artifact imports are forbidden:\n" + "\n".join(violations)
    )

    _assert_modules_unavailable(REMOVED_SHARED_LLM_ARTIFACT_MODULES)

    probe = run_json_probe(
        """
        import json

        import doc_processing.llm_io as llm_io

        symbols = (
            "extract_paper_id_from_part",
            "find_llm_model_dir",
            "find_llm_output_dir",
            "iter_model_part_files",
            "llm_output_path_for_reference_audit",
            "llm_output_path_for_split",
            "sanitize_model_name",
        )
        print(json.dumps({
            symbol: hasattr(llm_io, symbol)
            for symbol in symbols
        }, sort_keys=True))
        """
    )

    assert probe == {
        symbol: False
        for symbol in (
            "extract_paper_id_from_part",
            "find_llm_model_dir",
            "find_llm_output_dir",
            "iter_model_part_files",
            "llm_output_path_for_reference_audit",
            "llm_output_path_for_split",
            "sanitize_model_name",
        )
    }


def test_removed_shared_llm_runtime_imports_are_forbidden() -> None:
    violations = _collect_forbidden_imports(
        _iter_repo_and_app_python_files(),
        REMOVED_SHARED_LLM_RUNTIME_MODULES,
    )

    assert not violations, (
        "Removed shared LLM runtime imports are forbidden:\n" + "\n".join(violations)
    )

    _assert_modules_unavailable(REMOVED_SHARED_LLM_RUNTIME_MODULES)


def test_removed_shared_tex_source_imports_are_forbidden() -> None:
    violations = _collect_forbidden_imports(
        _iter_repo_and_app_python_files(),
        REMOVED_SHARED_TEX_SOURCE_MODULES,
    )

    assert not violations, (
        "Removed shared TeX source helper imports are forbidden:\n"
        + "\n".join(violations)
    )

    _assert_modules_unavailable(REMOVED_SHARED_TEX_SOURCE_MODULES)


def test_removed_shared_reference_linking_imports_are_forbidden() -> None:
    violations = _collect_forbidden_imports(
        _iter_repo_and_app_python_files(),
        REMOVED_SHARED_REFERENCE_LINKING_MODULES,
    )

    assert not violations, (
        "Removed shared reference-linking imports are forbidden:\n"
        + "\n".join(violations)
    )

    _assert_modules_unavailable(REMOVED_SHARED_REFERENCE_LINKING_MODULES)


def test_removed_shared_reference_mention_imports_are_forbidden() -> None:
    violations = _collect_forbidden_imports(
        _iter_repo_and_app_python_files(),
        REMOVED_SHARED_REFERENCE_MENTION_MODULES,
    )

    assert not violations, (
        "Removed shared reference mention imports are forbidden:\n"
        + "\n".join(violations)
    )

    _assert_modules_unavailable(REMOVED_SHARED_REFERENCE_MENTION_MODULES)


def test_shared_reference_parsing_does_not_expose_structured_mentions() -> None:
    probe = run_json_probe(
        """
        import json

        from doc_processing.latex_utils.references import parsing

        symbols = (
            "find_absolute_references",
            "parse_reference_mention",
            "extract_reference_mentions_from_text",
            "TEXTUAL_LABEL_TOKEN",
            "ReferenceMention",
            "ReferenceMentionKind",
        )
        print(json.dumps({
            symbol: hasattr(parsing, symbol)
            for symbol in symbols
        }, sort_keys=True))
        """
    )

    assert probe == {
        symbol: False
        for symbol in (
            "find_absolute_references",
            "parse_reference_mention",
            "extract_reference_mentions_from_text",
            "TEXTUAL_LABEL_TOKEN",
            "ReferenceMention",
            "ReferenceMentionKind",
        )
    }


def test_removed_small_legacy_shim_imports_are_forbidden() -> None:
    violations = _collect_forbidden_imports(
        _iter_repo_and_app_python_files(),
        REMOVED_SMALL_LEGACY_SHIM_MODULES,
    )

    assert not violations, (
        "Removed small legacy shim imports are forbidden:\n" + "\n".join(violations)
    )

    _assert_modules_unavailable(REMOVED_SMALL_LEGACY_SHIM_MODULES)


def test_shared_reference_contracts_do_not_expose_tex_linking_symbols() -> None:
    probe = run_json_probe(
        """
        import json

        from doc_processing.references import contracts

        symbols = (
            "ReferenceMention",
            "ReferenceMentionKind",
            "ReferenceResolutionResult",
            "ReferenceResolutionStatus",
            "ReferenceTarget",
            "ReferenceTargetKind",
            "reference_mention_from_payload",
            "reference_mention_to_payload",
            "reference_resolution_to_legacy_payload",
        )
        print(json.dumps({
            symbol: hasattr(contracts, symbol)
            for symbol in symbols
        }, sort_keys=True))
        """
    )

    assert probe == {
        symbol: False
        for symbol in (
            "ReferenceMention",
            "ReferenceMentionKind",
            "ReferenceResolutionResult",
            "ReferenceResolutionStatus",
            "ReferenceTarget",
            "ReferenceTargetKind",
            "reference_mention_from_payload",
            "reference_mention_to_payload",
            "reference_resolution_to_legacy_payload",
        )
    }


def test_research_llm_artifact_import_does_not_load_litellm_client_runtime() -> None:
    probe = run_json_probe(
        """
        import json
        import sys

        from doc_processing.research_pipeline.llm_artifacts import model_paths

        find_llm_output_dir = model_paths.find_llm_output_dir

        print(json.dumps({
            "callable": callable(find_llm_output_dir),
            "litellm": "litellm" in sys.modules,
            "litellm_client": "doc_processing.llm_io.litellm_client" in sys.modules,
        }, sort_keys=True))
        """
    )

    assert probe == {
        "callable": True,
        "litellm": False,
        "litellm_client": False,
    }


def test_reference_audit_default_prompt_is_research_owned() -> None:
    probe = run_json_probe(
        """
        import json

        from doc_processing.research_pipeline.s04_llm_inference import (
            run_llm_reference_audit,
        )
        from project_paths import PROJECT_ROOT, PROMPTS_ROOT

        default_prompt = run_llm_reference_audit.DEFAULT_PROMPT_FILE
        expected_prompt = (
            PROJECT_ROOT
            / "doc_processing"
            / "research_pipeline"
            / "s04_llm_inference"
            / "prompts"
            / "extract_refs.md"
        )
        old_prompt = PROMPTS_ROOT / "extract_refs.md"

        print(json.dumps({
            "default": str(default_prompt),
            "expected": default_prompt == expected_prompt,
            "old": default_prompt == old_prompt,
        }, sort_keys=True))
        """
    )

    assert probe["expected"] is True
    assert probe["old"] is False


def test_llm_client_config_import_does_not_load_runtime_dependencies() -> None:
    probe = run_json_probe(
        """
        import json
        import sys

        from doc_processing.llm_io.client_config import get_client

        print(json.dumps({
            "callable": callable(get_client),
            "dotenv": "dotenv" in sys.modules,
            "litellm": "litellm" in sys.modules,
        }, sort_keys=True))
        """
    )

    assert probe == {
        "callable": True,
        "dotenv": False,
        "litellm": False,
    }


def test_statement_normalize_import_does_not_load_matching_scoring_or_rapidfuzz() -> (
    None
):
    probe = run_json_probe(
        """
        import json
        import sys

        from doc_processing.latex_utils.statements.normalization import normalize_statement_text

        print(json.dumps({
            "callable": callable(normalize_statement_text),
            "matching_scoring": "doc_processing.matching.scoring" in sys.modules,
            "rapidfuzz": "rapidfuzz" in sys.modules,
        }, sort_keys=True))
        """
    )

    assert probe == {
        "callable": True,
        "matching_scoring": False,
        "rapidfuzz": False,
    }


def test_matching_types_import_does_not_load_matching_scoring_or_rapidfuzz() -> None:
    probe = run_json_probe(
        """
        import json
        import sys

        from doc_processing.matching.types import MatchScores

        print(json.dumps({
            "matching_scoring": "doc_processing.matching.scoring" in sys.modules,
            "perfect": MatchScores.perfect().composite,
            "rapidfuzz": "rapidfuzz" in sys.modules,
        }, sort_keys=True))
        """
    )

    assert probe == {
        "matching_scoring": False,
        "perfect": 100.0,
        "rapidfuzz": False,
    }


def test_statement_verifier_report_import_does_not_load_matching_scoring_or_rapidfuzz() -> (
    None
):
    probe = run_json_probe(
        """
        import json
        import sys

        import doc_processing.research_pipeline.s06_analysis.statement_verifier.report

        print(json.dumps({
            "matching_scoring": "doc_processing.matching.scoring" in sys.modules,
            "rapidfuzz": "rapidfuzz" in sys.modules,
        }, sort_keys=True))
        """
    )

    assert probe == {
        "matching_scoring": False,
        "rapidfuzz": False,
    }


def test_statement_verifier_types_import_does_not_load_matching_scoring_or_rapidfuzz() -> (
    None
):
    probe = run_json_probe(
        """
        import json
        import sys

        from doc_processing.research_pipeline.s06_analysis.statement_verifier.types import ThresholdConfig

        print(json.dumps({
            "matching_scoring": "doc_processing.matching.scoring" in sys.modules,
            "min_composite": ThresholdConfig.from_preset().min_composite,
            "rapidfuzz": "rapidfuzz" in sys.modules,
        }, sort_keys=True))
        """
    )

    assert probe == {
        "matching_scoring": False,
        "min_composite": 78.0,
        "rapidfuzz": False,
    }


def test_latex_parser_root_import_does_not_load_implementation_modules() -> None:
    probe = run_json_probe(
        """
        import json
        import sys

        import doc_processing.research_pipeline.s02_tex_extract.latex_parser as latex_parser

        print(json.dumps({
            "latex_utils_root": "doc_processing.latex_utils" in sys.modules,
            "module": latex_parser.__name__,
            "reference_linking": (
                "doc_processing.research_pipeline.s02_tex_extract."
                "latex_parser.reference_linking"
            ) in sys.modules,
            "statement_extraction": (
                "doc_processing.research_pipeline.s02_tex_extract."
                "latex_parser.statement_extraction"
            ) in sys.modules,
        }, sort_keys=True))
        """
    )

    assert probe == {
        "latex_utils_root": False,
        "module": "doc_processing.research_pipeline.s02_tex_extract.latex_parser",
        "reference_linking": False,
        "statement_extraction": False,
    }


def test_package_roots_do_not_expose_compatibility_symbols() -> None:
    probe = run_json_probe(
        """
        import json
        from importlib import import_module

        latex_utils = import_module("doc_processing.latex_utils")
        latex_parser = import_module(
            "doc_processing.research_pipeline.s02_tex_extract.latex_parser"
        )

        print(json.dumps({
            "latex_parser_all": hasattr(latex_parser, "__all__"),
            "latex_parser_parse": hasattr(latex_parser, "parse_statements"),
            "latex_utils_all": hasattr(latex_utils, "__all__"),
            "latex_utils_policy": hasattr(latex_utils, "ReferencePolicy"),
        }, sort_keys=True))
        """
    )

    assert probe == {
        "latex_parser_all": False,
        "latex_parser_parse": False,
        "latex_utils_all": False,
        "latex_utils_policy": False,
    }
