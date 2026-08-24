from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from doc_processing.latex_utils.statements.types import (
    CANONICAL_STATEMENT_TYPES,
    TYPE_ALIASES,
)
from doc_processing.tex_source import (
    TexCompilationArtifacts,
    TexSourceDiagnostic,
    extract_tex_directory,
)
from doc_processing.tex_source.contracts import proof_owner_type_is_compatible
from doc_processing.tex_source.extraction import _unavailable_result
from tests.doc_processing.tex_source.extraction_scenarios import (
    FakeAuxCompiler,
    _tex_result,
)


@pytest.mark.parametrize("canonical_type", CANONICAL_STATEMENT_TYPES)
def test_visible_proof_titles_do_not_override_structural_owner_for_every_type(
    tmp_path: Path,
    canonical_type: str,
) -> None:
    (tmp_path / "paper.tex").write_text(
        f"\\begin{{{canonical_type}}}\\label{{named}}Named."
        f"\\end{{{canonical_type}}}"
        f"\\begin{{{canonical_type}}}\\label{{adjacent}}Adjacent."
        f"\\end{{{canonical_type}}}"
        f"\\begin{{proof}}[Proof of {canonical_type.title()} 4.2]"
        "Proof body.\\end{proof}",
        encoding="utf-8",
    )
    compiler = FakeAuxCompiler(
        TexCompilationArtifacts(
            label_to_display_number={"named": "4.2", "adjacent": "4.3"},
        )
    )

    result = extract_tex_directory(tmp_path, aux_compiler=compiler)
    ownership = result.proof_candidates[0].ownership

    assert ownership.status == "resolved"
    assert ownership.claim_kind == "structural"
    assert ownership.claim_type is None
    assert ownership.raw_claim is None
    assert ownership.method == "structural"
    assert ownership.owner_statement_id == result.statements[1].tex_id


@pytest.mark.parametrize(
    "alias",
    sorted(set(TYPE_ALIASES) - set(CANONICAL_STATEMENT_TYPES)),
)
def test_visible_proof_title_aliases_have_no_owner_authority(
    tmp_path: Path,
    alias: str,
) -> None:
    (tmp_path / "paper.tex").write_text(
        "\\begin{theorem}\\label{named}Named.\\end{theorem}"
        "\\begin{theorem}\\label{adjacent}Adjacent.\\end{theorem}"
        f"\\begin{{proof}}[Proof of {alias.title()} 4.2]"
        "Proof body.\\end{proof}",
        encoding="utf-8",
    )
    compiler = FakeAuxCompiler(
        TexCompilationArtifacts(
            label_to_display_number={"named": "4.2", "adjacent": "4.3"},
        )
    )

    result = extract_tex_directory(tmp_path, aux_compiler=compiler)
    ownership = result.proof_candidates[0].ownership

    assert ownership.status == "resolved"
    assert ownership.claim_kind == "structural"
    assert ownership.raw_claim is None
    assert ownership.owner_statement_id == result.statements[1].tex_id


def test_proof_owner_type_compatibility_is_exact_except_theorem_claim() -> None:
    assert all(
        proof_owner_type_is_compatible(
            claim_type=canonical_type,
            owner_type=canonical_type,
        )
        for canonical_type in CANONICAL_STATEMENT_TYPES
    )
    assert proof_owner_type_is_compatible(
        claim_type="theorem",
        owner_type="claim",
    )
    assert not proof_owner_type_is_compatible(
        claim_type="claim",
        owner_type="theorem",
    )
    assert not proof_owner_type_is_compatible(
        claim_type="lemma",
        owner_type="claim",
    )


@pytest.mark.parametrize("schema_version", [True, 0, 2, "1"])
def test_extraction_result_rejects_unsupported_schema(schema_version: object) -> None:
    with pytest.raises(ValueError, match="schema version"):
        _tex_result(schema_version=schema_version)


def test_extraction_result_rejects_unknown_status() -> None:
    with pytest.raises(ValueError, match="unknown TeX extraction status"):
        _tex_result(status="unknown")


@pytest.mark.parametrize(
    "count",
    [True, -1, 1.5, "1"],
)
def test_extraction_result_rejects_invalid_unsupported_declaration_count(
    count: object,
) -> None:
    with pytest.raises(ValueError, match="declaration count"):
        _tex_result(unsupported_statement_declaration_count=count)


def test_statement_source_type_provenance_rejects_contradictory_claims(
    tmp_path: Path,
) -> None:
    (tmp_path / "paper.tex").write_text(
        r"\newtheorem{gadget}{Gadget}\begin{gadget}Body.\end{gadget}",
        encoding="utf-8",
    )
    statement = extract_tex_directory(tmp_path).statements[0]

    with pytest.raises(ValueError, match="provenance"):
        replace(statement, canonical_type="theorem", type_mapping="exact")
    with pytest.raises(ValueError, match="provenance"):
        replace(
            statement,
            canonical_type="other",
            source_environment="theorem",
            source_title=None,
            display_type="theorem",
            type_mapping="neutral",
        )


@pytest.mark.parametrize(
    ("status", "overrides"),
    [
        pytest.param(
            "available",
            {"selected_root": None},
            id="available-selected-root-canonicality",
        ),
        pytest.param(
            "available",
            {"selected_root": "other.tex"},
            id="available-selected-root-membership",
        ),
        pytest.param(
            "available",
            {"source_tree_hash": None},
            id="available-source-tree-hash-type",
        ),
        pytest.param(
            "available",
            {"source_tree_hash": ""},
            id="available-source-tree-hash-blank",
        ),
        pytest.param(
            "partial",
            {"selected_root": None},
            id="partial-status-classification",
        ),
    ],
)
def test_available_extraction_requires_source_graph_identity(
    status: str, overrides: dict[str, object]
) -> None:
    with pytest.raises(ValueError, match="selected root|source tree hash"):
        _tex_result(status=status, **overrides)


@pytest.mark.parametrize(
    "path",
    ["", "/main.tex", "../main.tex", "./main.tex", "dir//main.tex", "dir\\main.tex"],
)
def test_extraction_result_rejects_noncanonical_graph_paths(path: str) -> None:
    with pytest.raises(ValueError, match="canonical"):
        _tex_result(reachable_files=(path,))


@pytest.mark.parametrize(
    ("status", "field"),
    [
        pytest.param("unavailable", "statements", id="unavailable-statements"),
        pytest.param(
            "unavailable", "proof_candidates", id="unavailable-proof-candidates"
        ),
        pytest.param(
            "unavailable", "reference_mentions", id="unavailable-reference-mentions"
        ),
        pytest.param(
            "unavailable", "reference_targets", id="unavailable-reference-targets"
        ),
        pytest.param("invalid", "statements", id="invalid-status-classification"),
    ],
)
def test_nonavailable_extraction_rejects_hidden_semantic_graph(
    status: str, field: str
) -> None:
    with pytest.raises(ValueError, match="semantic graph"):
        _tex_result(
            status=status,
            selected_root=None,
            reachable_files=(),
            source_tree_hash=None,
            **{field: (object(),)},
        )


def test_unavailable_extraction_rejects_source_identity_and_compiler_artifacts() -> (
    None
):
    with pytest.raises(ValueError, match="source identity"):
        _tex_result(status="unavailable")

    with pytest.raises(ValueError, match="compiler artifacts"):
        _tex_result(
            status="unavailable",
            selected_root=None,
            reachable_files=(),
            source_tree_hash=None,
            compilation=TexCompilationArtifacts(
                label_to_display_number={"main": "1"},
            ),
        )


def test_invalid_extraction_uses_nonavailable_source_identity_branch() -> None:
    with pytest.raises(ValueError, match="source identity"):
        _tex_result(status="invalid")


def test_nonavailable_extraction_keeps_empty_aux_mapping_snapshots() -> None:
    labels: dict[str, str] = {}
    bibliography: dict[str, str] = {}
    compilation = TexCompilationArtifacts(
        label_to_display_number=labels,
        bibliography_key_to_marker=bibliography,
    )
    result = _tex_result(
        status="unavailable",
        selected_root=None,
        reachable_files=(),
        source_tree_hash=None,
        compilation=compilation,
    )

    labels["late"] = "1"
    bibliography["late"] = "2"

    assert result.compilation.mappings_available is False
    assert dict(result.compilation.label_to_display_number) == {}
    assert dict(result.compilation.bibliography_key_to_marker) == {}


def test_valid_extraction_variants_allow_empty_statements() -> None:
    assert _tex_result().status == "available"
    partial = _tex_result(
        status="partial",
        diagnostics=(
            TexSourceDiagnostic(
                code="read_failed", message="bounded", severity="error"
            ),
        ),
    )
    assert partial.partial_failure is True
    for status in ("unavailable", "invalid"):
        result = _tex_result(
            status=status,
            selected_root=None,
            reachable_files=(),
            source_tree_hash=None,
        )
        assert result.status == status


def test_unavailable_helper_rejects_malformed_status() -> None:
    with pytest.raises(ValueError, match="unknown TeX extraction status"):
        _unavailable_result((), status="typo")  # type: ignore[arg-type]
