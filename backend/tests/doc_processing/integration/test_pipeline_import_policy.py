from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest

from tests.doc_processing.integration.policy_helpers import (
    AllowedImport,
    AllowedExactImportFrom,
    AllowedModuleImport,
    AllowedPathPrefixImport,
    assert_module_symbols_absent,
    assert_modules_unavailable,
    collect_forbidden_imports,
    collect_sys_path_insert_calls,
    run_json_probe,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DOC_PROCESSING_ROOT = PROJECT_ROOT / "doc_processing"
TESTS_ROOT = PROJECT_ROOT / "tests"
PIPELINE_ROOT = DOC_PROCESSING_ROOT / "research_pipeline"
LATEX_UTILS_ROOT = DOC_PROCESSING_ROOT / "latex_utils"
LAYOUT_ROOT = DOC_PROCESSING_ROOT / "layout"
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
LEGACY_MARKDOWN_SPLITTING_SYMBOLS = ("split_sections_to_chunks",)
REMOVED_SHARED_LLM_ARTIFACT_SYMBOLS = (
    "extract_paper_id_from_part",
    "find_llm_model_dir",
    "find_llm_output_dir",
    "iter_model_part_files",
    "llm_output_path_for_reference_audit",
    "llm_output_path_for_split",
    "sanitize_model_name",
)
STRUCTURED_REFERENCE_MENTION_SYMBOLS = (
    "find_absolute_references",
    "parse_reference_mention",
    "extract_reference_mentions_from_text",
    "TEXTUAL_LABEL_TOKEN",
    "ReferenceMention",
    "ReferenceMentionKind",
)
TEX_LINKING_CONTRACT_SYMBOLS = (
    "ReferenceMention",
    "ReferenceMentionKind",
    "ReferenceResolutionResult",
    "ReferenceResolutionStatus",
    "ReferenceTarget",
    "ReferenceTargetKind",
)


def _iter_pipeline_python_files() -> list[Path]:
    return sorted(path for path in PIPELINE_ROOT.rglob("*.py") if path.is_file())


def _iter_layout_python_files() -> list[Path]:
    return sorted(path for path in LAYOUT_ROOT.rglob("*.py") if path.is_file())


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


ABSOLUTE_PIPELINE_IMPORT_ALLOWANCES = (
    AllowedModuleImport(
        module=RUN_VERIFY_GOLD_SET_CLI_IMPORT,
        path=RUN_VERIFY_GOLD_SET_WRAPPER,
    ),
    AllowedExactImportFrom(
        module=STATEMENT_VERIFIER_TYPES_IMPORT,
        path=STATEMENT_VERIFIER_MATCH_STATUS,
        imported_names=frozenset({"ThresholdConfig"}),
    ),
    AllowedPathPrefixImport(
        module=S06_PROGRAMMATIC_AUDIT_OWNER_IMPORT,
        path_parts_prefix=("doc_processing", "research_pipeline", "s06_analysis"),
    ),
)


@dataclass(frozen=True)
class ModuleSymbolAbsence:
    module_name: str
    symbols: tuple[str, ...]


@dataclass(frozen=True)
class ImportPolicyRule:
    name: str
    paths: Callable[[], list[Path]]
    forbidden_prefixes: frozenset[str]
    message: str
    allowed_imports: tuple[AllowedImport, ...] = ()
    resolve_relative_imports: bool = False
    unavailable_modules: frozenset[str] = frozenset()
    absent_symbols: tuple[ModuleSymbolAbsence, ...] = ()


IMPORT_POLICY_RULES = (
    ImportPolicyRule(
        name="pipeline-no-absolute-research-pipeline-imports",
        paths=_iter_pipeline_python_files,
        forbidden_prefixes=frozenset({"doc_processing.research_pipeline"}),
        message="Absolute pipeline imports are forbidden:",
        allowed_imports=ABSOLUTE_PIPELINE_IMPORT_ALLOWANCES,
    ),
    ImportPolicyRule(
        name="shared-doc-processing-no-research-pipeline",
        paths=_iter_non_research_doc_processing_python_files,
        forbidden_prefixes=frozenset({"doc_processing.research_pipeline"}),
        message="Shared doc_processing packages must not import research_pipeline:",
    ),
    ImportPolicyRule(
        name="shared-doc-processing-no-app-core",
        paths=_iter_non_research_doc_processing_python_files,
        forbidden_prefixes=frozenset({"app.core"}),
        message="Shared doc_processing packages must not import app.core:",
    ),
    ImportPolicyRule(
        name="shared-doc-processing-no-app-rag",
        paths=_iter_non_research_doc_processing_python_files,
        forbidden_prefixes=frozenset({"app.rag"}),
        message="Shared doc_processing packages must not import app.rag:",
    ),
    ImportPolicyRule(
        name="app-no-research-pipeline",
        paths=_iter_app_python_files,
        forbidden_prefixes=frozenset({"doc_processing.research_pipeline"}),
        message="app packages must not import research_pipeline:",
    ),
    ImportPolicyRule(
        name="shared-doc-processing-no-moved-statement-verifier",
        paths=_iter_non_research_doc_processing_python_files,
        forbidden_prefixes=frozenset({MOVED_STATEMENT_VERIFIER_IMPORT}),
        message=(
            "Shared doc_processing packages must not import statement verifier "
            "research code:"
        ),
    ),
    ImportPolicyRule(
        name="app-no-moved-statement-verifier",
        paths=_iter_app_python_files,
        forbidden_prefixes=frozenset({MOVED_STATEMENT_VERIFIER_IMPORT}),
        message="app packages must not import statement verifier research code:",
    ),
    ImportPolicyRule(
        name="pipeline-no-legacy-tex-parser-modules",
        paths=_iter_pipeline_python_files,
        forbidden_prefixes=frozenset(
            {
                "doc_processing.research_pipeline.s02_tex_extract.statement_parser",
                "doc_processing.research_pipeline.s02_tex_extract.reference_parser",
            }
        ),
        message="Legacy TeX parser imports are forbidden:",
    ),
    ImportPolicyRule(
        name="latex-utils-no-pipeline-modules",
        paths=lambda: sorted(
            path for path in LATEX_UTILS_ROOT.rglob("*.py") if path.is_file()
        ),
        forbidden_prefixes=frozenset({"doc_processing.research_pipeline"}),
        message="latex_utils must not depend on pipeline modules:",
    ),
    ImportPolicyRule(
        name="layout-no-extraction-statement-recovery",
        paths=_iter_layout_python_files,
        forbidden_prefixes=frozenset(
            {
                "doc_processing.extraction.statement_offsets",
                "doc_processing.extraction.statement_spans",
            }
        ),
        message="layout must not depend on extraction statement recovery modules:",
        resolve_relative_imports=True,
    ),
    ImportPolicyRule(
        name="removed-latex-utils-shim-imports",
        paths=_iter_repo_python_files,
        forbidden_prefixes=frozenset(
            {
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
        ),
        message="Removed latex_utils shim imports are forbidden:",
    ),
    ImportPolicyRule(
        name="removed-statement-verifier-imports",
        paths=_iter_repo_python_files,
        forbidden_prefixes=frozenset({"doc_processing.statement_verifier"}),
        message="Removed statement_verifier imports are forbidden:",
    ),
    ImportPolicyRule(
        name="removed-shared-llm-artifact-imports",
        paths=_iter_repo_python_files,
        forbidden_prefixes=frozenset(REMOVED_SHARED_LLM_ARTIFACT_MODULES),
        message="Removed shared LLM artifact imports are forbidden:",
        unavailable_modules=frozenset(REMOVED_SHARED_LLM_ARTIFACT_MODULES),
        absent_symbols=(
            ModuleSymbolAbsence(
                module_name="doc_processing.llm_io",
                symbols=REMOVED_SHARED_LLM_ARTIFACT_SYMBOLS,
            ),
        ),
    ),
    ImportPolicyRule(
        name="removed-shared-llm-runtime-imports",
        paths=_iter_repo_and_app_python_files,
        forbidden_prefixes=frozenset(REMOVED_SHARED_LLM_RUNTIME_MODULES),
        message="Removed shared LLM runtime imports are forbidden:",
        unavailable_modules=frozenset(REMOVED_SHARED_LLM_RUNTIME_MODULES),
    ),
    ImportPolicyRule(
        name="removed-shared-tex-source-imports",
        paths=_iter_repo_and_app_python_files,
        forbidden_prefixes=frozenset(REMOVED_SHARED_TEX_SOURCE_MODULES),
        message="Removed shared TeX source helper imports are forbidden:",
        unavailable_modules=frozenset(REMOVED_SHARED_TEX_SOURCE_MODULES),
    ),
    ImportPolicyRule(
        name="removed-shared-reference-linking-imports",
        paths=_iter_repo_and_app_python_files,
        forbidden_prefixes=frozenset(REMOVED_SHARED_REFERENCE_LINKING_MODULES),
        message="Removed shared reference-linking imports are forbidden:",
        unavailable_modules=frozenset(REMOVED_SHARED_REFERENCE_LINKING_MODULES),
    ),
    ImportPolicyRule(
        name="removed-shared-reference-mention-imports",
        paths=_iter_repo_and_app_python_files,
        forbidden_prefixes=frozenset(REMOVED_SHARED_REFERENCE_MENTION_MODULES),
        message="Removed shared reference mention imports are forbidden:",
        unavailable_modules=frozenset(REMOVED_SHARED_REFERENCE_MENTION_MODULES),
    ),
    ImportPolicyRule(
        name="removed-small-legacy-shim-imports",
        paths=_iter_repo_and_app_python_files,
        forbidden_prefixes=frozenset(REMOVED_SMALL_LEGACY_SHIM_MODULES),
        message="Removed small legacy shim imports are forbidden:",
        unavailable_modules=frozenset(REMOVED_SMALL_LEGACY_SHIM_MODULES),
    ),
)


def _render_violations(violations: list[object]) -> str:
    return "\n".join(str(violation) for violation in violations)


def test_collect_sys_path_insert_calls_reports_structured_violations(tmp_path) -> None:
    blocked_path = tmp_path / "blocked.py"
    allowed_path = tmp_path / "allowed.py"
    source = "import sys\nsys.path.insert(0, 'repo-root')\n"
    blocked_path.write_text(source, encoding="utf-8")
    allowed_path.write_text(source, encoding="utf-8")

    violations = collect_sys_path_insert_calls(
        [blocked_path, allowed_path],
        relative_to=tmp_path,
        allowed_paths={allowed_path},
    )

    assert len(violations) == 1
    violation = violations[0]
    assert violation.path == blocked_path
    assert violation.line == 2
    assert violation.kind == "call"
    assert violation.name == "sys.path.insert"
    assert violation.rendered == "blocked.py:2 sys.path.insert(...)"


def test_legacy_document_pipeline_package_is_absent() -> None:
    assert not DOCUMENT_PIPELINE_ROOT.exists()


def test_legacy_statement_verifier_package_is_absent() -> None:
    assert not STATEMENT_VERIFIER_ROOT.exists()
    assert_modules_unavailable({"doc_processing.statement_verifier"})


@pytest.mark.parametrize(
    ("module_name", "symbols"),
    [
        pytest.param(
            "doc_processing.markdown.splitting",
            LEGACY_MARKDOWN_SPLITTING_SYMBOLS,
            id="markdown-splitting-legacy-section-splitter",
        ),
        pytest.param(
            "doc_processing.latex_utils.references.parsing",
            STRUCTURED_REFERENCE_MENTION_SYMBOLS,
            id="shared-reference-parsing-structured-mentions",
        ),
        pytest.param(
            "doc_processing.references.contracts",
            TEX_LINKING_CONTRACT_SYMBOLS,
            id="shared-reference-contracts-tex-linking",
        ),
        pytest.param(
            "doc_processing.latex_utils",
            ("__all__", "ReferencePolicy"),
            id="package-root-latex-utils",
        ),
        pytest.param(
            "doc_processing.research_pipeline.s02_tex_extract.latex_parser",
            ("__all__", "parse_statements"),
            id="package-root-latex-parser",
        ),
    ],
)
def test_removed_compatibility_symbols_remain_absent(
    module_name: str,
    symbols: tuple[str, ...],
) -> None:
    assert_module_symbols_absent(module_name, symbols)


@pytest.mark.parametrize(
    "rule",
    [pytest.param(rule, id=rule.name) for rule in IMPORT_POLICY_RULES],
)
def test_import_removal_policy(rule: ImportPolicyRule) -> None:
    violations = collect_forbidden_imports(
        rule.paths(),
        set(rule.forbidden_prefixes),
        relative_to=PROJECT_ROOT,
        allowed_imports=rule.allowed_imports,
        resolve_relative_imports=rule.resolve_relative_imports,
    )
    assert not violations, f"{rule.message}\n{_render_violations(violations)}"

    if rule.unavailable_modules:
        assert_modules_unavailable(set(rule.unavailable_modules))
    for absence in rule.absent_symbols:
        assert_module_symbols_absent(absence.module_name, absence.symbols)


def test_pipeline_does_not_bootstrap_sys_path() -> None:
    violations = collect_sys_path_insert_calls(
        _iter_pipeline_python_files(),
        relative_to=PROJECT_ROOT,
        allowed_paths={RUN_VERIFY_GOLD_SET_WRAPPER},
    )

    assert not violations, (
        "sys.path bootstrap is forbidden in pipeline modules:\n"
        + _render_violations(violations)
    )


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


@pytest.mark.parametrize(
    ("probe_code", "expected"),
    [
        pytest.param(
            """
            import json
            import sys

            from doc_processing.latex_utils.statements.normalization import normalize_statement_text

            print(json.dumps({
                "callable": callable(normalize_statement_text),
                "matching_scoring": "doc_processing.matching.scoring" in sys.modules,
                "rapidfuzz": "rapidfuzz" in sys.modules,
            }, sort_keys=True))
            """,
            {
                "callable": True,
                "matching_scoring": False,
                "rapidfuzz": False,
            },
            id="statement-normalization",
        ),
        pytest.param(
            """
            import json
            import sys

            from doc_processing.matching.types import MatchScores

            print(json.dumps({
                "matching_scoring": "doc_processing.matching.scoring" in sys.modules,
                "perfect": MatchScores.perfect().composite,
                "rapidfuzz": "rapidfuzz" in sys.modules,
            }, sort_keys=True))
            """,
            {
                "matching_scoring": False,
                "perfect": 100.0,
                "rapidfuzz": False,
            },
            id="matching-types",
        ),
        pytest.param(
            """
            import json
            import sys

            import doc_processing.research_pipeline.s06_analysis.statement_verifier.report

            print(json.dumps({
                "matching_scoring": "doc_processing.matching.scoring" in sys.modules,
                "rapidfuzz": "rapidfuzz" in sys.modules,
            }, sort_keys=True))
            """,
            {
                "matching_scoring": False,
                "rapidfuzz": False,
            },
            id="statement-verifier-report",
        ),
        pytest.param(
            """
            import json
            import sys

            from doc_processing.research_pipeline.s06_analysis.statement_verifier.types import ThresholdConfig

            print(json.dumps({
                "matching_scoring": "doc_processing.matching.scoring" in sys.modules,
                "min_composite": ThresholdConfig.from_preset().min_composite,
                "rapidfuzz": "rapidfuzz" in sys.modules,
            }, sort_keys=True))
            """,
            {
                "matching_scoring": False,
                "min_composite": 78.0,
                "rapidfuzz": False,
            },
            id="statement-verifier-types",
        ),
    ],
)
def test_imports_do_not_load_matching_scoring_or_rapidfuzz(
    probe_code: str,
    expected: dict[str, object],
) -> None:
    probe = run_json_probe(probe_code)

    assert probe == expected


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
