from __future__ import annotations

from dataclasses import fields
from inspect import signature

from doc_processing.tex_source.contracts import (
    TexReferenceTarget,
    TexSourceSpan,
    TexStatement,
)
from doc_processing.tex_source.reference_linking.mention_contracts import (
    ReferenceMention,
)
from doc_processing.tex_source.reference_linking.mention_resolver import (
    ReferenceResolutionPolicy,
    resolve_reference_mention,
)
from doc_processing.tex_source.reference_linking.target_index import (
    StatementReferenceFacts,
    build_statement_reference_target_index,
    build_statement_reference_target_index_from_facts,
    enrich_tex_reference_target_index,
)


def _statement(index: int, label: str) -> TexStatement:
    return TexStatement(
        tex_id=f"statement-{index}",
        canonical_type="theorem",
        environment_name="theorem",
        latex_label=label,
        display_number=None,
        raw_tex="A statement.",
        span=TexSourceSpan("main.tex", index, index + 1, 1, 1),
        source_order=index,
    )


def _targets():
    index = build_statement_reference_target_index(
        [_statement(0, "thm:one")],
        aux_label_to_number={"thm:one": "1.1", "eq:aux": "3.14"},
    )
    return enrich_tex_reference_target_index(
        index,
        parser_targets=[
            TexReferenceTarget(
                target_id="equation",
                target_kind="equation",
                latex_label="eq:out",
                display_number="2.4",
            ),
            TexReferenceTarget(
                target_id="bibliography",
                target_kind="bibliography",
                bibliography_key="Smith24",
            ),
            TexReferenceTarget(
                target_id="figure", target_kind="figure", latex_label="fig:main"
            ),
            TexReferenceTarget(
                target_id="section", target_kind="label", latex_label="sec:intro"
            ),
            TexReferenceTarget(
                target_id="aux-bibliography",
                target_kind="bibliography",
                bibliography_key="Aux24",
                citation_marker="12",
                provenance="aux_bibcite",
            ),
        ],
        non_math_label_scopes={"fig:main": "figure"},
    )


def test_resolver_signature_exposes_only_real_policy_knobs() -> None:
    assert (
        "source_statement_index" not in signature(resolve_reference_mention).parameters
    )
    assert {field.name for field in fields(ReferenceResolutionPolicy)} == {
        "reference_scope",
        "aux_compile_available",
        "allow_non_math_targets",
    }


def test_resolver_preserves_command_target_precedence() -> None:
    result = resolve_reference_mention(
        ReferenceMention(
            raw_text=r"\ref{thm:one}",
            kind="absolute",
            label="thm:one",
            command="ref",
        ),
        _targets(),
    )
    assert result.status == "linked"
    assert result.target is not None
    assert result.target.target_kind == "statement"
    assert result.target.statement_id == "statement-0"


def test_resolver_handles_aux_eqref_and_compile_unavailable() -> None:
    targets = _targets()
    aux_mention = ReferenceMention(
        raw_text=r"\eqref{eq:aux}",
        kind="absolute",
        label="eq:aux",
        command="eqref",
    )
    aux_result = resolve_reference_mention(aux_mention, targets)
    repeated_result = resolve_reference_mention(aux_mention, targets)
    missing_result = resolve_reference_mention(
        ReferenceMention(
            raw_text=r"\ref{missing}",
            kind="absolute",
            label="missing",
            command="ref",
        ),
        targets,
        policy=ReferenceResolutionPolicy(aux_compile_available=False),
    )
    assert aux_result.target is not None
    assert repeated_result.target is aux_result.target
    assert aux_result.target.target_id == "tex-target-aux-equation-eq:aux"
    assert aux_result.target.provenance == "aux_label"
    assert [
        target.target_id
        for target in targets.targets
        if target.target_id == aux_result.target.target_id
    ] == ["tex-target-aux-equation-eq:aux"]
    assert missing_result.reason == "compile_unavailable"


def test_resolver_reports_ambiguous_and_out_of_scope() -> None:
    targets = build_statement_reference_target_index_from_facts(
        [_statement(0, "thm:1"), _statement(1, "thm-1")],
        [
            StatementReferenceFacts(
                statement_index=0, statement_type="theorem", locator="1"
            ),
            StatementReferenceFacts(
                statement_index=1, statement_type="theorem", locator="1"
            ),
        ],
    )
    ambiguous = resolve_reference_mention(
        ReferenceMention(
            raw_text="Theorem 1",
            kind="absolute",
            ref_type="theorem",
            locator="1",
        ),
        targets,
    )
    scoped = resolve_reference_mention(
        ReferenceMention(
            raw_text=r"\ref{fig:main}",
            kind="absolute",
            label="fig:main",
            command="ref",
        ),
        _targets(),
    )
    assert ambiguous.reason == "ambiguous"
    assert ambiguous.candidate_count == 2
    assert scoped.status == "out_of_scope"
    assert scoped.metadata["scope_reason"] == "figure"


def test_typed_reference_uses_number_before_label_suffix() -> None:
    statements = [_statement(0, "thm:numbered"), _statement(1, "thm:1")]
    targets = build_statement_reference_target_index_from_facts(
        statements,
        [
            StatementReferenceFacts(
                statement_index=0,
                statement_type="theorem",
                locator="1",
                labels=("thm:numbered",),
            ),
            StatementReferenceFacts(
                statement_index=1,
                statement_type="theorem",
                locator=None,
                labels=("thm:1",),
            ),
        ],
    )
    result = resolve_reference_mention(
        ReferenceMention(
            raw_text="Theorem 1",
            kind="absolute",
            ref_type="theorem",
            locator="1",
        ),
        targets,
    )
    assert result.target is not None
    assert result.target.statement_id == "statement-0"


def test_neutral_source_types_with_same_number_remain_distinct() -> None:
    statements = [_statement(0, "widget:1"), _statement(1, "gadget:1")]
    targets = build_statement_reference_target_index_from_facts(
        statements,
        [
            StatementReferenceFacts(
                statement_index=0,
                statement_type="other",
                source_type="Widget",
                locator="1",
            ),
            StatementReferenceFacts(
                statement_index=1,
                statement_type="other",
                source_type="Gadget",
                locator="1",
            ),
        ],
    )

    widget = resolve_reference_mention(
        ReferenceMention(
            raw_text="Widget 1",
            kind="absolute",
            ref_type="widget",
            locator="1",
            metadata={"_source_type_discriminator": True},
        ),
        targets,
    )
    gadget = resolve_reference_mention(
        ReferenceMention(
            raw_text="Gadget 1",
            kind="absolute",
            ref_type="gadget",
            locator="1",
            metadata={"_source_type_discriminator": True},
        ),
        targets,
    )

    assert widget.target is not None
    assert widget.target.statement_id == "statement-0"
    assert gadget.target is not None
    assert gadget.target.statement_id == "statement-1"


def test_resolver_links_source_and_aux_bibliography() -> None:
    source_result = resolve_reference_mention(
        ReferenceMention(
            raw_text=r"\cite{smith24}",
            kind="semantic",
            citation="[smith24]",
            citation_items=("smith24",),
        ),
        _targets(),
    )
    aux_result = resolve_reference_mention(
        ReferenceMention(
            raw_text="[12]",
            kind="semantic",
            citation="[12]",
            citation_items=("12",),
        ),
        _targets(),
    )
    assert source_result.target is not None
    assert source_result.target.bibliography_key == "Smith24"
    assert aux_result.target is not None
    assert aux_result.target.bibliography_key == "Aux24"
