import json
from pathlib import Path
import shutil

import pytest

from doc_processing.tex_source import (
    TexCompilationArtifacts,
    extract_tex_directory,
)
from doc_processing.latex_utils.references.normalization import (
    normalize_source_label_key,
)
from doc_processing.research_pipeline.s02_tex_extract.legacy_serialization import (
    legacy_payload_from_result,
)
from doc_processing.research_pipeline.s02_tex_extract import (
    extract_statements_from_tex as research_module,
)

DATA_ROOT = Path(__file__).resolve().parents[2] / "fixtures" / "statement_sources"
COMPATIBILITY_ROOT = (
    Path(__file__).resolve().parents[2]
    / "fixtures"
    / "research_statement_compatibility"
)


def _first_structural_diff(actual: object, expected: object, path: str = "$") -> str:
    if type(actual) is not type(expected):
        return f"{path}: {type(actual).__name__} != {type(expected).__name__}"
    if isinstance(actual, dict) and isinstance(expected, dict):
        if actual.keys() != expected.keys():
            return f"{path}: keys {list(actual)} != {list(expected)}"
        for key in actual:
            if actual[key] != expected[key]:
                return _first_structural_diff(
                    actual[key], expected[key], f"{path}.{key}"
                )
    if isinstance(actual, list) and isinstance(expected, list):
        if len(actual) != len(expected):
            return f"{path}: list lengths {len(actual)} != {len(expected)}"
        for index, (actual_item, expected_item) in enumerate(
            zip(actual, expected, strict=True)
        ):
            if actual_item != expected_item:
                return _first_structural_diff(
                    actual_item, expected_item, f"{path}[{index}]"
                )
    return f"{path}: {actual!r} != {expected!r}"


def _fixture_paths(fixture_name: str) -> tuple[Path, Path, Path]:
    root = COMPATIBILITY_ROOT / fixture_name
    source_root = root / "source"
    expected_path = root / "expected.json"
    aux_path = root / "aux.json"
    assert source_root.is_dir(), f"tracked source fixture missing: {source_root}"
    assert expected_path.is_file(), f"tracked golden fixture missing: {expected_path}"
    assert aux_path.is_file(), f"tracked AUX fixture missing: {aux_path}"
    return source_root, expected_path, aux_path


def _deterministic_aux(aux_path: Path) -> TexCompilationArtifacts:
    raw = json.loads(aux_path.read_text(encoding="utf-8"))
    assert isinstance(raw, dict)
    engine = raw.get("engine")
    labels = raw.get("labels")
    bibliography = raw.get("bibliography")
    assert isinstance(engine, str) and engine
    assert isinstance(labels, dict)
    assert isinstance(bibliography, dict)
    normalized_labels = {
        normalized: str(number)
        for label, number in labels.items()
        if (normalized := normalize_source_label_key(label)) is not None
    }
    assert len(normalized_labels) == len(labels)
    return TexCompilationArtifacts(
        label_to_display_number=normalized_labels,
        bibliography_key_to_marker={
            str(key): str(marker) for key, marker in bibliography.items()
        },
    )


def _assert_compatibility_golden(fixture_name: str, synthetic_id: str) -> None:
    source_root, expected_path, aux_path = _fixture_paths(fixture_name)

    result = extract_tex_directory(
        source_root,
        aux_compiler=lambda _root: _deterministic_aux(aux_path),
    )
    actual = legacy_payload_from_result(result, paper_id=synthetic_id)
    expected = json.loads(expected_path.read_text(encoding="utf-8"))

    assert actual == expected, _first_structural_diff(actual, expected)


def test_synthetic_case_sensitive_source_aux_identity_payload_golden() -> None:
    # This fixture intentionally records the consequences of retiring case-folded
    # source/AUX joins: case-distinct keys abstain, exact candidates remain distinct,
    # and statement targets do not inherit display numbers from differently-cased keys.
    _assert_compatibility_golden(
        "case-sensitive-references", "synthetic-case-references"
    )


def test_synthetic_proof_ownership_full_payload_golden() -> None:
    _assert_compatibility_golden("proof-ownership", "synthetic-proof-ownership")


def test_synthetic_clever_reference_objects_golden() -> None:
    _assert_compatibility_golden("clever-references", "synthetic-clever-references")


def test_missing_tracked_compatibility_fixture_is_a_failure() -> None:
    with pytest.raises(AssertionError, match="tracked source fixture missing"):
        _fixture_paths("missing-paper")


def test_stage02_writer_emits_complete_compatible_payload(
    tmp_path: Path, monkeypatch
) -> None:
    paper_id = "synthetic-proof-ownership"
    fixture_root = COMPATIBILITY_ROOT / "proof-ownership"
    paper_root = tmp_path / "synthetic-bucket" / paper_id
    source_root = paper_root / f"{paper_id}_source"
    paper_root.mkdir(parents=True)
    shutil.copytree(fixture_root / "source", source_root)
    (paper_root / f"{paper_id}_source.tar.gz").write_bytes(b"tracked fixture")
    aux = _deterministic_aux(fixture_root / "aux.json")

    def deterministic_compile(source: Path, **kwargs):
        assert source == source_root
        assert kwargs == {"timeout_seconds": 45.0}
        return TexCompilationArtifacts(
            label_to_display_number=aux.label_to_display_number,
            bibliography_key_to_marker=aux.bibliography_key_to_marker,
            traced_root="synthetic-proof-ownership.tex",
            traced_inputs=("synthetic-proof-ownership.tex",),
        )

    monkeypatch.setattr(research_module, "compile_aux_source", deterministic_compile)

    actual = research_module.process_paper(paper_id, tmp_path)
    expected = json.loads((fixture_root / "expected.json").read_text(encoding="utf-8"))

    assert actual == expected, _first_structural_diff(actual, expected)
    assert (
        json.loads((paper_root / "statements.json").read_text(encoding="utf-8"))
        == expected
    )


def _parse_fixture_statements(fixture_name: str) -> list[dict]:
    source_dir = DATA_ROOT / fixture_name
    assert source_dir.exists(), f"fixture source directory missing: {source_dir}"

    result = extract_tex_directory(source_dir)
    return legacy_payload_from_result(result, paper_id=f"synthetic-{fixture_name}")[
        "statements"
    ]


def _statement_projection(statements: list[dict]) -> list[dict]:
    return [
        {
            "source_file_rel": item.get("source_file_rel"),
            "line_number": item.get("line_number"),
            "type": item.get("type"),
            "label": item.get("label"),
        }
        for item in statements
    ]


def _expected_projection(
    source_file_rel: str,
    rows: list[tuple[int, str, str | None]],
) -> list[dict]:
    return [
        {
            "source_file_rel": source_file_rel,
            "line_number": line_number,
            "type": statement_type,
            "label": label,
        }
        for line_number, statement_type, label in rows
    ]


def test_basic_statement_types_fixture_recovers_three_statements() -> None:
    statements = _parse_fixture_statements("basic-statement-types")

    assert _statement_projection(statements) == _expected_projection(
        "synthetic-statements.tex",
        [
            (1, "theorem", None),
            (5, "corollary", None),
            (9, "lemma", None),
        ],
    )


def test_labeled_statement_types_fixture_recovers_six_statements() -> None:
    statements = _parse_fixture_statements("labeled-statement-types")

    assert _statement_projection(statements) == _expected_projection(
        "synthetic-labeled-statements.tex",
        [
            (1, "lemma", "fixture:amber-loss"),
            (6, "remark", None),
            (10, "remark", "fixture:violet-loss"),
            (15, "lemma", "fixture:cobalt-transform"),
            (20, "lemma", "fixture:generated-loss"),
            (25, "theorem", "fixture:theta-update"),
        ],
    )


def test_algorithm_environment_fixture_recovers_algorithm() -> None:
    statements = _parse_fixture_statements("algorithm-environment")

    assert _statement_projection(statements) == _expected_projection(
        "synthetic-algorithm.tex",
        [
            (1, "algorithm", "alg:reader"),
        ],
    )


def test_large_environment_catalog_fixture_recovers_environments() -> None:
    source_dir = DATA_ROOT / "large-environment-catalog"
    assert source_dir.exists(), f"fixture source directory missing: {source_dir}"
    result = extract_tex_directory(source_dir)
    statements = legacy_payload_from_result(
        result,
        paper_id="synthetic-large-environment-catalog",
    )["statements"]

    cipher_statements = [
        statement
        for statement in result.statements
        if statement.source_environment == "cipher"
    ]
    assert len(cipher_statements) == 2
    for statement in cipher_statements:
        assert statement.canonical_type == "other"
        assert statement.type_mapping == "neutral"
        assert statement.source_environment == "cipher"
        assert statement.source_title == "Cipher"
        assert statement.display_type == "Cipher"

    assert _statement_projection(statements) == _expected_projection(
        "synthetic-environment-catalog.tex",
        [
            (3, "definition", "fixture:catalog-01"),
            (8, "theorem", "fixture:catalog-02"),
            (13, "theorem", "fixture:catalog-03"),
            (18, "theorem", "fixture:catalog-04"),
            (23, "corollary", "fixture:catalog-05"),
            (28, "proposition", "fixture:catalog-06"),
            (33, "example", "fixture:catalog-07"),
            (38, "problem", None),
            (42, "theorem", "fixture:catalog-08"),
            (47, "algorithm", "fixture:catalog-09"),
            (52, "corollary", "fixture:catalog-10"),
            (57, "remark", "fixture:catalog-11"),
            (62, "lemma", "fixture:catalog-12"),
            (67, "remark", "fixture:catalog-13"),
            (72, "corollary", "fixture:catalog-14"),
            (77, "remark", "fixture:catalog-15"),
            (82, "lemma", "fixture:catalog-16"),
            (87, "theorem", "fixture:catalog-17"),
            (92, "remark", "fixture:catalog-18"),
            (97, "remark", "fixture:catalog-19"),
            (102, "corollary", "fixture:catalog-20"),
            (107, "remark", "fixture:catalog-21"),
            (112, "remark", "fixture:catalog-22"),
            (117, "remark", "fixture:catalog-23"),
            (122, "remark", "fixture:catalog-24"),
            (127, "problem", None),
            (131, "theorem", "fixture:catalog-25"),
            (136, "corollary", "fixture:catalog-26"),
            (141, "algorithm", "fixture:catalog-27"),
            (146, "other", "fixture:catalog-28"),
            (151, "other", "fixture:catalog-29"),
            (156, "problem", None),
            (160, "problem", None),
            (164, "corollary", None),
            (168, "theorem", "fixture:catalog-30"),
            (173, "remark", "fixture:catalog-31"),
            (178, "remark", None),
            (182, "remark", "fixture:catalog-32"),
            (187, "definition", "fixture:catalog-33"),
            (192, "definition", "fixture:catalog-34"),
            (197, "problem", None),
            (201, "proposition", "fixture:catalog-35"),
            (206, "problem", None),
            (210, "definition", "fixture:catalog-36"),
            (215, "definition", "fixture:catalog-37"),
            (220, "theorem", "fixture:catalog-38"),
            (225, "algorithm", "fixture:catalog-39"),
            (230, "algorithm", "fixture:catalog-40"),
        ],
    )


def test_macro_blocking_fixture_keeps_macro_definitions_blocked() -> None:
    statements = _parse_fixture_statements("macro-blocking")

    assert statements == []


def test_proof_boundary_fixture_does_not_swallow_later_statements() -> None:
    statements = _parse_fixture_statements("proof-boundary")

    assert _statement_projection(statements) == _expected_projection(
        "synthetic-proof-boundary.tex",
        [
            (3, "theorem", None),
            (15, "remark", None),
            (19, "theorem", "fixture:proof-01"),
            (24, "definition", None),
            (28, "definition", None),
            (32, "definition", None),
            (36, "definition", None),
            (40, "theorem", "fixture:proof-02"),
            (45, "algorithm", "fixture:proof-03"),
            (50, "proposition", "fixture:proof-04"),
            (55, "theorem", "fixture:proof-05"),
            (60, "proposition", "fixture:proof-06"),
            (65, "theorem", "fixture:proof-07"),
            (70, "algorithm", "fixture:proof-07"),
            (75, "definition", None),
            (79, "definition", None),
            (83, "proposition", None),
            (87, "algorithm", "fixture:proof-08"),
            (92, "remark", None),
            (96, "definition", None),
            (100, "lemma", None),
        ],
    )

    first_proof = statements[0]["proof"] or ""
    # Exact proof boundaries cover the statement/proof swallowing regression.
    assert first_proof.startswith(
        "\\begin{proof}\n"
        "Place the synthetic files \\texttt{amber.py} and \\texttt{violet.py}\n"
        "in a temporary directory beside the invented input\n"
        "\\texttt{synthetic\\textunderscore token\\textunderscore tray.txt}.\n"
    )
    assert first_proof.endswith(
        "Therefore, the fictional tray assignment from \\cite{SYNTHETIC42}\n"
        "has the required boundary behavior.\n\\end{proof}"
    )
    assert "\\begin{Rmk}" not in first_proof
