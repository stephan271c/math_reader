from pathlib import Path

from doc_processing.research_pipeline.s06_analysis.statement_verifier.cli import (
    build_parser as build_verifier_parser,
)
from doc_processing.research_pipeline.s06_analysis.statement_verifier.policy_eval import (
    build_parser as build_policy_eval_parser,
)
from doc_processing.research_pipeline.workspace import (
    DEFAULT_DATA_ROOT,
    DEFAULT_PROCESSED_OUTPUT_ROOT,
    DEFAULT_REPORTS_ROOT,
)


REPOSITORY_ROOT = Path(__file__).resolve().parents[4]


def test_research_workspace_defaults_are_repository_local() -> None:
    assert DEFAULT_DATA_ROOT == REPOSITORY_ROOT / "data"
    assert DEFAULT_PROCESSED_OUTPUT_ROOT == REPOSITORY_ROOT / "processed_output"
    assert DEFAULT_REPORTS_ROOT == REPOSITORY_ROOT / "reports"


def test_research_cli_defaults_use_research_workspace() -> None:
    verifier_parser = build_verifier_parser()
    assert verifier_parser.get_default("data_dir") == DEFAULT_DATA_ROOT

    policy_eval_parser = build_policy_eval_parser()
    assert policy_eval_parser.get_default("data_dir") == DEFAULT_DATA_ROOT / "1-100"
    assert (
        policy_eval_parser.get_default("processed_dir")
        == DEFAULT_PROCESSED_OUTPUT_ROOT / "1-100"
    )
    assert (
        policy_eval_parser.get_default("output_json")
        == DEFAULT_REPORTS_ROOT
        / "statement_verifier"
        / "1-100"
        / "policy_evaluation.json"
    )
