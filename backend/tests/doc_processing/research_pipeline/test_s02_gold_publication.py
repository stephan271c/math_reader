from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import pytest

from doc_processing.research_pipeline.s02_tex_extract import (
    extract_statements_from_tex as research_module,
)
from doc_processing.research_pipeline.s02_tex_extract.gold_publication import (
    assess_gold_eligibility,
    compare_gold_membership,
)
from doc_processing.tex_source import (
    TexCompilationArtifacts,
    extract_tex_directory,
)


def _trusted_compilation(target: str, *inputs: str) -> TexCompilationArtifacts:
    return TexCompilationArtifacts(
        traced_root=target,
        traced_inputs=inputs or (target,),
    )


def test_gold_eligibility_requires_available_statement_extraction(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        r"\documentclass{article}\newtheorem{claim}{Claim}"
        r"\begin{claim}One.\end{claim}",
        encoding="utf-8",
    )
    trusted = extract_tex_directory(
        tmp_path,
        aux_compiler=lambda _root: _trusted_compilation("main.tex"),
    )
    static = extract_tex_directory(tmp_path)

    assert assess_gold_eligibility(trusted).eligible is True
    assert assess_gold_eligibility(static).eligible is True

    declaration_only = tmp_path / "declaration-only"
    declaration_only.mkdir()
    (declaration_only / "main.tex").write_text(
        r"\documentclass{article}\newtheorem{claim}{Claim}",
        encoding="utf-8",
    )
    empty = extract_tex_directory(
        declaration_only,
        aux_compiler=lambda _root: _trusted_compilation("main.tex"),
    )
    assert assess_gold_eligibility(empty).reasons == ("no_statements",)


def test_trace_occurrence_or_statement_order_contradiction_is_ineligible(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        r"\documentclass{article}\input{body}\input{body}", encoding="utf-8"
    )
    (tmp_path / "body.tex").write_text(
        r"\begin{theorem}Repeated.\end{theorem}", encoding="utf-8"
    )
    result = extract_tex_directory(
        tmp_path,
        aux_compiler=lambda _root: _trusted_compilation(
            "main.tex", "main.tex", "body.tex", "body.tex"
        ),
    )

    occurrence_mismatch = replace(
        result,
        source_occurrences=("main.tex", "body.tex"),
    )
    reversed_statements = replace(result, statements=tuple(reversed(result.statements)))
    missing_position = replace(
        result,
        statements=(
            replace(result.statements[0], document_position=None),
            *result.statements[1:],
        ),
    )

    assert assess_gold_eligibility(occurrence_mismatch).reasons == (
        "statement_position_contradiction",
    )
    assert assess_gold_eligibility(reversed_statements).reasons == (
        "statement_position_contradiction",
    )
    assert assess_gold_eligibility(missing_position).eligible is True


def _paper_tree(tmp_path: Path, paper_id: str) -> tuple[Path, Path]:
    paper_root = tmp_path / "bucket" / paper_id
    source_root = paper_root / f"{paper_id}_source"
    source_root.mkdir(parents=True)
    (source_root / "main.tex").write_text(
        r"\documentclass{article}\begin{theorem}Gold.\end{theorem}",
        encoding="utf-8",
    )
    (paper_root / f"{paper_id}_source.tar.gz").write_bytes(b"retained-source")
    return paper_root, source_root


def test_untrusted_regeneration_stages_without_overwriting_or_cleanup(
    tmp_path: Path,
    monkeypatch,
) -> None:
    paper_id = "9999.00001"
    paper_root, source_root = _paper_tree(tmp_path, paper_id)
    (source_root / "main.tex").write_text(r"\documentclass{article}", encoding="utf-8")
    output = paper_root / "statements.json"
    old_bytes = b'{"paper_id":"existing","statements":[]}'
    output.write_bytes(old_bytes)
    monkeypatch.setattr(
        research_module,
        "compile_aux_source",
        lambda source, **kwargs: TexCompilationArtifacts(),
    )

    published = research_module.process_paper(
        paper_id,
        tmp_path,
        cleanup=True,
    )

    assert published is None
    assert output.read_bytes() == old_bytes
    assert (paper_root / "statements.staged.json").is_file()
    assert source_root.is_dir()
    assert (paper_root / f"{paper_id}_source.tar.gz").is_file()


def test_trusted_regeneration_atomically_replaces_then_cleans_source(
    tmp_path: Path,
    monkeypatch,
) -> None:
    paper_id = "9999.00002"
    paper_root, source_root = _paper_tree(tmp_path, paper_id)
    output = paper_root / "statements.json"
    output.write_text('{"paper_id":"existing","statements":[]}', encoding="utf-8")

    def deterministic_compile(source: Path, **kwargs) -> TexCompilationArtifacts:
        assert source == source_root
        assert kwargs == {"timeout_seconds": 45.0}
        return _trusted_compilation("main.tex")

    monkeypatch.setattr(
        research_module,
        "compile_aux_source",
        deterministic_compile,
    )

    published = research_module.process_paper(
        paper_id,
        tmp_path,
        cleanup=True,
    )

    assert published is not None
    assert json.loads(output.read_text(encoding="utf-8")) == published
    assert not (paper_root / "statements.staged.json").exists()
    assert not source_root.exists()
    assert not (paper_root / f"{paper_id}_source.tar.gz").exists()


def test_publication_failure_preserves_old_gold_stage_and_sources(
    tmp_path: Path,
    monkeypatch,
) -> None:
    paper_id = "9999.00003"
    paper_root, source_root = _paper_tree(tmp_path, paper_id)
    output = paper_root / "statements.json"
    old_bytes = b'{"paper_id":"existing","statements":[]}'
    output.write_bytes(old_bytes)
    monkeypatch.setattr(
        research_module,
        "compile_aux_source",
        lambda source, **kwargs: _trusted_compilation("main.tex"),
    )

    def fail_publish(stage: Path, destination: Path) -> None:
        assert stage.parent == destination.parent
        raise OSError("simulated atomic replacement failure")

    monkeypatch.setattr(research_module, "publish_staged_gold", fail_publish)

    with pytest.raises(OSError, match="atomic replacement failure"):
        research_module.process_paper(paper_id, tmp_path, cleanup=True)

    assert output.read_bytes() == old_bytes
    assert (paper_root / "statements.staged.json").is_file()
    assert source_root.is_dir()
    assert (paper_root / f"{paper_id}_source.tar.gz").is_file()


def test_malformed_existing_gold_is_staged_without_replacement(
    tmp_path: Path,
    monkeypatch,
) -> None:
    paper_id = "9999.00004"
    paper_root, source_root = _paper_tree(tmp_path, paper_id)
    output = paper_root / "statements.json"
    old_bytes = b'{"statements":[{"type":"Theorem"}]}'
    output.write_bytes(old_bytes)
    monkeypatch.setattr(
        research_module,
        "compile_aux_source",
        lambda source, **kwargs: _trusted_compilation("main.tex"),
    )

    assert research_module.process_paper(paper_id, tmp_path, cleanup=True) is None
    assert output.read_bytes() == old_bytes
    assert (paper_root / "statements.staged.json").is_file()
    assert source_root.is_dir()


def test_gold_membership_comparison_is_normalized_and_occurrence_aware() -> None:
    previous = {
        "statements": [
            {"type": "Theorem", "statement": "  Shared   result. "},
            {"type": "Theorem", "statement": "Shared result."},
            {"type": "Lemma", "statement": "Old only."},
        ]
    }
    candidate = {
        "paper_id": "fixture",
        "statements": [
            {"type": "Theorem", "statement": "Shared result."},
            {"type": "Corollary", "statement": "New only."},
        ],
    }

    comparison = compare_gold_membership(previous, candidate)

    assert comparison is not None
    assert (
        comparison.old_count,
        comparison.new_count,
        comparison.shared_count,
        comparison.old_only_count,
        comparison.new_only_count,
    ) == (3, 2, 1, 2, 1)
