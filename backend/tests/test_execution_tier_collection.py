from __future__ import annotations

from functools import cache
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from tests.safety import TEST_SUBPROCESS_TIMEOUT_SECONDS, sanitized_subprocess_env


pytestmark = pytest.mark.toolchain


_REQUIRED_TIER_EXPRESSIONS = {
    "domain": (
        "domain and not postgres and not postgres_concurrency and not network "
        "and not slow and not toolchain and not research and not migration"
    ),
    "component": (
        "component and not postgres and not postgres_concurrency and not network "
        "and not slow and not toolchain and not research and not migration"
    ),
    "toolchain": (
        "toolchain and not postgres and not postgres_concurrency and not migration "
        "and not network"
    ),
    "postgres": "postgres",
    "postgres_concurrency": "postgres_concurrency",
    "migration": "migration",
}
_EXPECTED_CI_MATRICES = {
    "backend-domain": ("domain", "component", "toolchain"),
}
_EXPECTED_CI_POSTGRES_TIERS = ("postgres", "postgres_concurrency", "migration")
_LIVE_MINERU_TARGET = (
    "tests/app/ingestion/test_mineru_executable_contract.py::"
    "test_opt_in_live_mineru_provider_emits_reviewed_v2_boundary_shape"
)
_INVALID_MIGRATION_FIXTURE_TARGET = (
    "tests/app/collection_cases/migration_with_application_database_fixture.py"
)
_INVALID_COMPONENT_FIXTURE_TARGET = (
    "tests/app/collection_cases/component_with_application_database_fixture.py"
)

_COLLECTION_TARGETS = {
    "domain": (
        "tests/doc_processing/tex_source/test_synctex_page_hints.py::"
        "test_extraction_attaches_statement_and_proof_page_hints"
    ),
    "component": (
        "tests/app/core/test_settings.py::test_valid_ocr_task_time_limits_are_preserved"
    ),
    "toolchain": (
        "tests/app/test_startup_maintenance.py::"
        "test_worker_import_rejects_embedding_width_before_task_registration"
    ),
    "postgres": (
        "tests/app/db/test_nul_stripping_types.py::"
        "test_string_text_and_json_types_strip_nul_chars_on_persist"
    ),
    "postgres_concurrency": (
        "tests/app/external_sources/"
        "test_repository_projection_races_postgres.py::"
        "test_projection_publication_mutex_closes_dependency_discovery_races"
    ),
    # Probe the owning module so renaming a baseline test cannot stale this node.
    "migration": "tests/app/db/test_postgres_migrations.py",
}

_CORRECTED_CLASSIFICATIONS = (
    (
        "postgres",
        "tests/app/external_sources/test_sync.py::"
        "test_manual_sync_uses_canonical_embedded_document_path",
    ),
    (
        "postgres",
        "tests/app/external_sources/test_sync.py::"
        "test_nlab_sync_resolves_only_admitted_cross_corpus_targets",
    ),
    (
        "component",
        "tests/app/db/test_production_schema_contract.py::"
        "test_production_schema_report_is_generated_byte_for_byte",
    ),
    (
        "migration",
        "tests/app/db/test_production_schema_contract.py::"
        "test_fresh_head_catalog_is_the_exact_manifest",
    ),
    (
        "component",
        "tests/app/chat/agent/tool/test_pdf_chat_tool_runtime.py::"
        "test_pdf_chat_tool_runtime_exposes_parsed_project_id",
    ),
    (
        "component",
        "tests/app/chat/agent/test_pdf_chat_agent_factory.py::"
        "test_internal_compiler_accepts_fixed_model_resolver",
    ),
    (
        "postgres",
        "tests/app/chat/agent/test_pdf_chat_agent_runtime.py::"
        "test_pdf_chat_agent_can_switch_models_per_turn_with_context",
    ),
    (
        "postgres",
        "tests/app/chat/agent/test_pdf_chat_agent_runtime.py::"
        "test_pdf_chat_agent_constructs_one_model_for_multiple_rounds",
    ),
    (
        "postgres",
        "tests/app/chat/agent/test_pdf_chat_agent_runtime.py::"
        "test_pdf_chat_agent_constructs_isolated_models_for_concurrent_runs",
    ),
    (
        "postgres_concurrency",
        "tests/app/db/test_postgres_contracts.py::"
        "test_independent_sessions_coordinate_unique_admission_without_sleeps",
    ),
    (
        "toolchain",
        "tests/app/ingestion/test_mineru_executable_contract.py::"
        "test_timeout_terminates_and_reaps_the_fake_cli_process_group",
    ),
    (
        "toolchain",
        "tests/app/test_startup_maintenance.py::"
        "test_worker_import_rejects_embedding_width_before_task_registration",
    ),
    (
        "toolchain",
        "tests/e2e/test_live_model_launcher.py::"
        "test_launcher_refuses_ambient_repository_compose_services",
    ),
)


@cache
def _collect_nodes(
    marker_expression: str,
    targets: tuple[str, ...] = (),
) -> tuple[subprocess.CompletedProcess[str], tuple[str, ...]]:
    completed = subprocess.run(
        (
            sys.executable,
            "-m",
            "pytest",
            "--collect-only",
            "-q",
            "-m",
            marker_expression,
            *targets,
        ),
        cwd=".",
        env=sanitized_subprocess_env({"PYTHONHASHSEED": "0"}),
        capture_output=True,
        check=False,
        text=True,
        timeout=TEST_SUBPROCESS_TIMEOUT_SECONDS,
    )
    selected_nodes = tuple(
        line for line in completed.stdout.splitlines() if line.startswith("tests/")
    )
    return completed, selected_nodes


def _collection_diagnostics(
    marker_expression: str,
    completed: subprocess.CompletedProcess[str],
) -> str:
    return (
        f"marker expression: {marker_expression!r}\n"
        f"return code: {completed.returncode}\n"
        f"stdout:\n{completed.stdout}\n"
        f"stderr:\n{completed.stderr}"
    )


def _load_workflow() -> dict[str, object]:
    workflow = yaml.safe_load(
        Path("../.github/workflows/test-safety.yml").read_text(encoding="utf-8")
    )
    assert isinstance(workflow, dict)
    return workflow


def _workflow_job(workflow: dict[str, object], job_name: str) -> dict[str, object]:
    jobs = workflow.get("jobs")
    assert isinstance(jobs, dict)
    job = jobs.get(job_name)
    assert isinstance(job, dict), f"missing workflow job: {job_name}"
    return job


def _workflow_matrix_tiers(job: dict[str, object]) -> tuple[str, ...]:
    strategy = job.get("strategy")
    assert isinstance(strategy, dict)
    matrix = strategy.get("matrix")
    assert isinstance(matrix, dict)
    assert set(matrix) == {"tier"}
    tiers = matrix["tier"]
    assert isinstance(tiers, list)
    assert all(isinstance(tier, str) for tier in tiers)
    return tuple(tiers)


def _workflow_postgres_tier_steps(job: dict[str, object]) -> list[dict[str, object]]:
    steps = job.get("steps")
    assert isinstance(steps, list)
    return [
        step
        for step in steps
        if isinstance(step, dict)
        and str(step.get("run", "")).startswith("bash scripts/run-tests-bounded.sh ")
    ]


def test_required_lane_expressions_collect_one_exclusive_execution_tier() -> None:
    for tier, expected_node in _COLLECTION_TARGETS.items():
        marker_expression = _REQUIRED_TIER_EXPRESSIONS[tier]
        completed, selected_nodes = _collect_nodes(
            marker_expression,
            (expected_node,),
        )
        diagnostics = _collection_diagnostics(marker_expression, completed)

        assert completed.returncode == 0, diagnostics
        assert selected_nodes, diagnostics
        selected_targets = {
            node.partition("[")[0] if "::" in expected_node else node.partition("::")[0]
            for node in selected_nodes
        }
        assert selected_targets == {expected_node}, diagnostics


def test_corrected_resource_contracts_collect_in_their_owning_tier() -> None:
    for tier, expected_node in _CORRECTED_CLASSIFICATIONS:
        marker_expression = _REQUIRED_TIER_EXPRESSIONS[tier]
        completed, selected_nodes = _collect_nodes(
            marker_expression,
            (expected_node,),
        )
        diagnostics = _collection_diagnostics(marker_expression, completed)

        assert completed.returncode == 0, diagnostics
        assert {node.partition("[")[0] for node in selected_nodes} == {expected_node}, (
            diagnostics
        )


def test_database_backed_sync_does_not_collect_in_toolchain() -> None:
    sync_targets = tuple(
        node for tier, node in _CORRECTED_CLASSIFICATIONS if tier == "postgres"
    )
    completed, selected_nodes = _collect_nodes(
        _REQUIRED_TIER_EXPRESSIONS["toolchain"],
        sync_targets,
    )

    assert completed.returncode == 5, _collection_diagnostics(
        _REQUIRED_TIER_EXPRESSIONS["toolchain"], completed
    )
    assert selected_nodes == ()


def test_live_mineru_contract_remains_exclusively_network_owned() -> None:
    network_collection, network_nodes = _collect_nodes(
        "network",
        (_LIVE_MINERU_TARGET,),
    )
    assert network_collection.returncode == 0, _collection_diagnostics(
        "network", network_collection
    )
    assert network_nodes == (_LIVE_MINERU_TARGET,)

    toolchain_collection, toolchain_nodes = _collect_nodes(
        _REQUIRED_TIER_EXPRESSIONS["toolchain"],
        (_LIVE_MINERU_TARGET,),
    )
    assert toolchain_collection.returncode == 5, _collection_diagnostics(
        _REQUIRED_TIER_EXPRESSIONS["toolchain"], toolchain_collection
    )
    assert toolchain_nodes == ()


def test_database_free_application_test_collects_without_postgres_configuration() -> (
    None
):
    target = _COLLECTION_TARGETS["component"]
    completed, selected_nodes = _collect_nodes(
        _REQUIRED_TIER_EXPRESSIONS["component"],
        (target,),
    )

    assert completed.returncode == 0, completed.stderr
    assert selected_nodes == (target,)


@pytest.mark.parametrize("tier", ("postgres", "postgres_concurrency", "migration"))
def test_service_lanes_fail_clearly_without_explicit_database(tier: str) -> None:
    completed = subprocess.run(
        ("bash", "scripts/run-tests-bounded.sh", tier, "--collect-only"),
        cwd=".",
        env=sanitized_subprocess_env(),
        capture_output=True,
        check=False,
        text=True,
        timeout=TEST_SUBPROCESS_TIMEOUT_SECONDS,
    )

    assert completed.returncode == 2
    assert f"POSTGRES_TEST_DATABASE_URL must be set for the {tier} lane." in (
        completed.stderr
    )


def test_migration_tier_rejects_ordinary_application_database_fixtures() -> None:
    completed, _selected_nodes = _collect_nodes(
        "migration",
        (_INVALID_MIGRATION_FIXTURE_TARGET,),
    )

    assert completed.returncode != 0
    diagnostics = f"{completed.stdout}\n{completed.stderr}"
    assert "marked migration but requests ordinary application PostgreSQL fixtures" in (
        diagnostics
    )
    assert "session_factory" in diagnostics
    assert "disposable migration database" in diagnostics


def test_explicit_non_database_tier_rejects_postgres_fixture() -> None:
    completed, _selected_nodes = _collect_nodes(
        "component",
        (_INVALID_COMPONENT_FIXTURE_TARGET,),
    )

    assert completed.returncode != 0
    diagnostics = f"{completed.stdout}\n{completed.stderr}"
    assert _INVALID_COMPONENT_FIXTURE_TARGET in diagnostics
    assert "session_factory" in diagnostics
    assert "resolves to execution tier component" in diagnostics
    assert "Supported PostgreSQL tiers are postgres and postgres_concurrency" in (
        diagnostics
    )


def test_required_tier_expressions_match_bounded_runner_assignments() -> None:
    runner = Path("scripts/run-tests-bounded.sh").read_text(encoding="utf-8")

    domain_suffix = _REQUIRED_TIER_EXPRESSIONS["domain"].removeprefix("domain")
    assert _REQUIRED_TIER_EXPRESSIONS["component"] == f"component{domain_suffix}"
    assert (f'domain|component)\n    marker="$tier{domain_suffix}"') in runner

    toolchain_suffix = _REQUIRED_TIER_EXPRESSIONS["toolchain"].removeprefix("toolchain")
    assert (f'slow|toolchain|research)\n    marker="$tier{toolchain_suffix}"') in runner

    service_tiers = ("postgres", "postgres_concurrency", "migration")
    assert all(_REQUIRED_TIER_EXPRESSIONS[tier] == tier for tier in service_tiers)
    service_case = runner.partition("  postgres|postgres_concurrency|migration)")[2]
    service_case = service_case.partition("    ;;")[0]
    assert 'marker="$tier"' in service_case


def test_ci_uses_exact_required_backend_lane_matrices() -> None:
    workflow = _load_workflow()

    for job_name, expected_tiers in _EXPECTED_CI_MATRICES.items():
        job = _workflow_job(workflow, job_name)
        strategy = job.get("strategy")
        assert isinstance(strategy, dict)
        assert strategy.get("matrix") == {"tier": list(expected_tiers)}
        assert _workflow_matrix_tiers(job) == expected_tiers
        assert job.get("if") == "needs.changes.outputs.backend == 'true'"
        steps = job.get("steps")
        assert isinstance(steps, list)
        tier_steps = [
            step
            for step in steps
            if isinstance(step, dict)
            and "run-tests-bounded.sh" in str(step.get("run", ""))
        ]
        assert len(tier_steps) == 1
        assert tier_steps[0]["run"] == (
            "bash scripts/run-tests-bounded.sh ${{ matrix.tier }}"
        )
        assert tier_steps[0].get("working-directory") == "backend"
        assert "if" not in tier_steps[0]


def test_ci_runs_all_postgres_lanes_serially_without_hiding_failures() -> None:
    job = _workflow_job(_load_workflow(), "backend-postgres")

    assert "strategy" not in job
    assert job.get("if") == "needs.changes.outputs.backend == 'true'"
    assert job.get("timeout-minutes") == 25
    assert not job.get("continue-on-error")
    env = job.get("env")
    assert isinstance(env, dict)
    assert env.get("TEST_REQUIRE_AGGREGATE_TIMEOUT") == "1"
    assert env.get("TEST_REQUIRE_MEMORY_BOUND") == "1"

    tier_steps = _workflow_postgres_tier_steps(job)
    assert [step["run"] for step in tier_steps] == [
        f"bash scripts/run-tests-bounded.sh {tier}"
        for tier in _EXPECTED_CI_POSTGRES_TIERS
    ]
    for step in tier_steps:
        assert step.get("working-directory") == "backend"
        # A failed lane must not suppress the remaining checks or turn CI green.
        assert step.get("if") == (
            "${{ !cancelled() && steps.postgres_preflight.outcome == 'success' }}"
        )
        assert not step.get("continue-on-error")

    steps = job["steps"]
    assert isinstance(steps, list)
    preflight = next(step for step in steps if step.get("id") == "postgres_preflight")
    assert steps.index(preflight) < steps.index(tier_steps[0])
    assert "if" not in preflight
    assert not preflight.get("continue-on-error")
    cleanup = steps[-1]
    assert cleanup.get("if") == "always()"
    assert "docker rm --force math-reader-postgres-test" in cleanup["run"]


def test_required_local_and_ci_tier_node_unions_are_exact_and_disjoint() -> None:
    local_nodes: dict[str, set[str]] = {}
    for tier, marker_expression in _REQUIRED_TIER_EXPRESSIONS.items():
        completed, selected_nodes = _collect_nodes(marker_expression)
        diagnostics = _collection_diagnostics(marker_expression, completed)
        assert completed.returncode == 0, diagnostics
        assert selected_nodes, diagnostics
        local_nodes[tier] = set(selected_nodes)

    tiers = tuple(local_nodes)
    for index, tier in enumerate(tiers):
        for other_tier in tiers[index + 1 :]:
            assert local_nodes[tier].isdisjoint(local_nodes[other_tier]), (
                f"required tiers overlap: {tier} and {other_tier}"
            )

    required_local_union = set().union(*local_nodes.values())
    baseline_expression = "not research and not network"
    baseline_collection, selected_baseline_nodes = _collect_nodes(baseline_expression)
    baseline_diagnostics = _collection_diagnostics(
        baseline_expression, baseline_collection
    )
    assert baseline_collection.returncode == 0, baseline_diagnostics
    assert selected_baseline_nodes, baseline_diagnostics
    deterministic_nodes = set(selected_baseline_nodes)
    assert required_local_union == deterministic_nodes, (
        "required-only:\n"
        f"{sorted(required_local_union - deterministic_nodes)!r}\n"
        "baseline-only:\n"
        f"{sorted(deterministic_nodes - required_local_union)!r}"
    )

    workflow = _load_workflow()
    ci_tiers = tuple(
        tier
        for job_name in _EXPECTED_CI_MATRICES
        for tier in _workflow_matrix_tiers(_workflow_job(workflow, job_name))
    ) + tuple(
        str(step["run"]).removeprefix("bash scripts/run-tests-bounded.sh ")
        for step in _workflow_postgres_tier_steps(
            _workflow_job(workflow, "backend-postgres")
        )
    )
    required_ci_union = set().union(*(local_nodes[tier] for tier in ci_tiers))
    assert required_ci_union == required_local_union
