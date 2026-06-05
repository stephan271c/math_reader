from doc_processing.extraction.contracts import ExtractionConfig
from project_paths import (
    DATA_ROOT,
    PROJECT_ROOT,
    PROMPTS_ROOT,
    PROCESSED_OUTPUT_ROOT,
    REPORTS_ROOT,
    WORKSPACE_ROOT,
)
from doc_processing.research_pipeline.s06_analysis.statement_verifier.cli import (
    build_parser as build_verifier_parser,
)
from doc_processing.research_pipeline.s06_analysis.statement_verifier.policy_eval import (
    build_parser as build_policy_eval_parser,
)


def test_project_roots_are_stable() -> None:
    assert PROJECT_ROOT.name == "backend"
    assert WORKSPACE_ROOT == PROJECT_ROOT.parent
    assert PROMPTS_ROOT == PROJECT_ROOT / "doc_processing" / "prompts"
    assert DATA_ROOT == WORKSPACE_ROOT / "data"
    assert PROCESSED_OUTPUT_ROOT == WORKSPACE_ROOT / "processed_output"
    assert REPORTS_ROOT == WORKSPACE_ROOT / "reports"


def test_prompt_defaults_point_into_backend_project() -> None:
    assert ExtractionConfig().prompt_file == PROMPTS_ROOT / "extract_statements.md"


def test_cli_defaults_point_to_workspace_roots() -> None:
    verifier_parser = build_verifier_parser()
    assert verifier_parser.get_default("data_dir") == DATA_ROOT

    policy_eval_parser = build_policy_eval_parser()
    assert policy_eval_parser.get_default("data_dir") == DATA_ROOT / "1-100"
    assert (
        policy_eval_parser.get_default("processed_dir")
        == PROCESSED_OUTPUT_ROOT / "1-100"
    )
    assert (
        policy_eval_parser.get_default("output_json")
        == REPORTS_ROOT / "statement_verifier" / "1-100" / "policy_evaluation.json"
    )
