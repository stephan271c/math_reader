from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from doc_processing.matching.content import PreparedStatementContent, score_content
from doc_processing.reconciliation.statement_body_repair import (
    StatementBodyRepairDecision,
)
from doc_processing.research_pipeline.s06_analysis.statement_repair_evaluation import (
    ArtifactDigest,
    NeighborAnchor,
    OcrCandidateEvidence,
    ProductionRepairEvidence,
    RepairEvaluationManifest,
    RepairReviewLabel,
    SelectedStatementRepairCase,
    aggregate_research_decisions,
    build_repair_case_id,
    evaluate_selected_statement_case,
    text_sha256,
    write_repair_evaluation,
)
from doc_processing.text_spans import TextSpan
from doc_processing.tex_source.display_projection import TEX_DISPLAY_PROJECTOR_VERSION


TEX = (
    "Every bounded continuous function on the compact domain has a maximum "
    "and a minimum."
)
LLM = "Every bounded continuous function on the compact domain."
PARTIAL = "Every bounded continuous function on the compact domain"


def _ocr(body: str, start: int = 100, *, tex_body: str = TEX) -> OcrCandidateEvidence:
    return OcrCandidateEvidence(
        TextSpan(start, start + len(body)),
        body,
        "heading",
        score_content(
            PreparedStatementContent.from_text(tex_body),
            PreparedStatementContent.from_text(body),
        ),
        "theorem",
        "1",
    )


def _case(
    *,
    suffix: str = "a",
    cohort: str = "selected_identity",
    accepted: OcrCandidateEvidence | None = None,
    partial: OcrCandidateEvidence | None = None,
    runner: OcrCandidateEvidence | None = None,
    projection: str | None = TEX,
    existing: TextSpan | None = TextSpan(100, 140),
    protected: tuple[TextSpan, ...] = (),
    neighbors: tuple[NeighborAnchor, ...] = (),
    production_action: str | None = None,
    production_reason: str | None = None,
    llm: str = LLM,
    tex: str = TEX,
    raw_tex: str = TEX,
    related: bool = False,
    unsupported: bool = False,
    projection_status: str | None = None,
    production_decision_sha256: str = "f" * 64,
) -> SelectedStatementRepairCase:
    tex_id = f"tex-{suffix}"
    llm_id = f"part.json#{suffix}"
    projected = projection
    repair = None
    if production_action is not None:
        assert production_reason is not None
        source = {
            "keep": "llm",
            "replace_from_ocr": "ocr",
            "replace_from_tex": "tex",
        }[production_action]
        repair = ProductionRepairEvidence(
            production_action,  # type: ignore[arg-type]
            production_reason,
            source,  # type: ignore[arg-type]
            text_sha256(TEX) if production_action != "keep" else None,
            (
                (projection_status or "rendered")  # type: ignore[arg-type]
                if production_action == "replace_from_tex"
                else None
            ),
            production_decision_sha256,
        )
    return SelectedStatementRepairCase(
        build_repair_case_id("paper-a", tex_id, llm_id),
        "paper-a",
        "development",
        cohort,  # type: ignore[arg-type]
        tex_id,
        "theorem",
        llm_id,
        ("verifier_identity_selected",) if cohort == "selected_identity" else (),
        tex,
        raw_tex,
        llm,
        projected,
        (projection_status or "rendered") if projected is not None else "abstained",  # type: ignore[arg-type]
        TEX_DISPLAY_PROJECTOR_VERSION if projected is not None else None,
        text_sha256(projected) if projected is not None else None,
        () if projected is not None else ("unsupported_command: fixture",),
        "accepted" if accepted is not None else "completeness_gate",
        accepted,
        partial,
        runner,
        existing,
        neighbors,
        protected,
        repair,
        related,
        unsupported,
    )


def test_nonselected_cohorts_remain_observable_without_authority() -> None:
    for cohort in ("retained_only_diagnostic", "different_identity_negative"):
        decision = evaluate_selected_statement_case(
            _case(cohort=cohort, accepted=_ocr(TEX), production_action=None)
        )
        assert decision.action == "not_a_candidate"
        assert decision.proposed_body is None


def test_case_rejects_production_tex_digest_that_differs_from_reviewed_body() -> None:
    case = _case(
        partial=_ocr(PARTIAL),
        production_action="replace_from_tex",
        production_reason="fixture",
    )
    assert case.production_repair is not None
    with pytest.raises(ValueError, match="disagrees with reviewed projection"):
        replace(
            case,
            production_repair=replace(
                case.production_repair,
                final_body_sha256="0" * 64,
            ),
        )


@pytest.mark.parametrize("projection_status", ["rendered", "best_effort"])
def test_canonical_tex_decision_digest_is_preserved_in_research_case(
    projection_status: str,
) -> None:
    canonical = StatementBodyRepairDecision(
        "tex-canonical",
        "part.json#canonical",
        "replace_from_tex",
        "fixture TeX replacement",
        original_body=LLM,
        final_tex_body=TEX,
        tex_projection_status=projection_status,  # type: ignore[arg-type]
    )
    evidence = ProductionRepairEvidence.from_decision(canonical)
    case = _case(
        suffix=f"canonical-{projection_status}",
        partial=_ocr(PARTIAL),
        projection_status=projection_status,
        production_action="replace_from_tex",
        production_reason="fixture TeX replacement",
        production_decision_sha256=evidence.canonical_decision_sha256,
    )
    assert evidence == case.production_repair
    assert case.to_payload()["production_repair"] == {
        "action": "replace_from_tex",
        "reason": "fixture TeX replacement",
        "body_source": "tex",
        "final_body_sha256": text_sha256(TEX),
        "tex_projection_status": projection_status,
        "canonical_decision_sha256": evidence.canonical_decision_sha256,
    }


def test_canonical_keep_and_ocr_decisions_keep_exact_body_sources() -> None:
    keep = StatementBodyRepairDecision("tex-keep", "part.json#0", "keep", "fixture")
    start = 100
    end = start + len(TEX)
    span_id = hashlib.sha256(f"{start}:{end}:{TEX}".encode()).hexdigest()
    ocr = StatementBodyRepairDecision(
        "tex-ocr",
        "part.json#1",
        "replace_from_ocr",
        "fixture",
        original_body=LLM,
        final_ocr_body=TEX,
        ocr_start_offset=start,
        ocr_end_offset=end,
        accepted_ocr_span_id=span_id,
    )
    assert ProductionRepairEvidence.from_decision(keep).body_source == "llm"
    ocr_evidence = ProductionRepairEvidence.from_decision(ocr)
    assert ocr_evidence.body_source == "ocr"
    assert ocr_evidence.final_body_sha256 == text_sha256(TEX)


def test_verifier_only_pair_is_challenger_not_production_baseline() -> None:
    case = _case(suffix="verifier-only", accepted=_ocr(TEX))
    decision = evaluate_selected_statement_case(case)
    aggregate = aggregate_research_decisions((case,), (decision,))
    assert case.production_repair is None
    assert decision.action == "repair_from_ocr"
    assert decision.to_payload()["evidence_kind"] == "synthetic_challenger"
    assert aggregate["production_baseline"] == {
        "represented_decision_count": 0,
        "actions": {},
        "body_sources": {},
        "tex_projection_statuses": {},
    }


def test_accepted_complete_ocr_repairs_whole_body_with_exact_provenance() -> None:
    accepted = _ocr(TEX)
    decision = evaluate_selected_statement_case(
        _case(
            accepted=accepted,
            production_action="replace_from_ocr",
            production_reason="one complete safe OCR statement span accepted",
        )
    )
    assert decision.action == "repair_from_ocr"
    assert decision.proposed_body == TEX
    assert decision.occurrence_anchor is not None
    assert decision.occurrence_anchor.kind == "accepted_ocr_locator"
    assert decision.location.kind == "accepted_ocr_exact"
    assert decision.location.exact_final_body_ocr_equality is True
    assert decision.to_payload()["replacement_body_authority"] == {
        "source": "ocr",
        "complete": True,
        "faithful": True,
    }
    assert decision.to_payload()["authority_delta"] == {
        "statement_type": 0,
        "numbering": 0,
        "proof": 0,
        "equations": 0,
        "references": 0,
        "mapping": 0,
    }


def test_equivalent_content_with_formatting_noise_is_kept() -> None:
    formatted = "Every  bounded continuous function on the compact domain."
    decision = evaluate_selected_statement_case(
        _case(
            accepted=_ocr(TEX),
            llm=formatted,
            tex=formatted,
            projection=formatted,
            raw_tex=formatted,
            production_action="keep",
            production_reason="LLM body already covers the TeX statement",
        )
    )
    assert decision.action == "keep_complete"


def test_projection_only_tokens_do_not_create_an_authored_tex_omission() -> None:
    matching = " ".join(f"term{index}" for index in range(40))
    display = (
        matching + " additional rendered semantic content spans ten tokens here now"
    )
    llm = matching.replace(" ", "  ", 1)
    case = _case(
        suffix="effective-coverage",
        accepted=_ocr(matching, tex_body=matching),
        tex=matching,
        raw_tex=display,
        projection=display,
        llm=llm,
        production_action="keep",
        production_reason="OCR candidate lacks sufficient TeX coverage",
    )
    assert case.accepted_ocr is not None
    assert case.accepted_ocr.scores.multiset_recall == 1.0
    decision = evaluate_selected_statement_case(case)
    assert decision.material_omission is False
    assert decision.action == "keep_complete"
    aggregate = aggregate_research_decisions((case,), (decision,))
    assert aggregate["branched_funnel"]["complete_ocr_body"] == 0


def test_accepted_ocr_omission_recall_uses_effective_display_projection() -> None:
    matching = " ".join(f"term{index}" for index in range(40))
    display = matching + " final clause"
    llm = matching.replace(" ", "  ", 1)
    case = _case(
        suffix="effective-omission",
        accepted=_ocr(matching, tex_body=matching),
        tex=matching,
        raw_tex=display,
        projection=display,
        llm=llm,
        production_action="keep",
        production_reason="LLM body already covers the TeX statement",
    )
    assert case.accepted_ocr is not None
    assert case.accepted_ocr.scores.multiset_recall == 1.0
    decision = evaluate_selected_statement_case(case)
    assert decision.material_omission is False
    assert decision.action == "keep_complete"


def test_half_truncated_ocr_anchors_full_tex_projection_without_llm_containment() -> (
    None
):
    partial = _ocr(PARTIAL)
    decision = evaluate_selected_statement_case(
        _case(partial=partial, existing=TextSpan(170, 210))
    )
    assert decision.action == "repair_from_tex"
    assert decision.proposed_body == TEX
    assert decision.occurrence_anchor is not None
    assert decision.occurrence_anchor.kind == "rejected_partial_ocr"
    assert decision.location.kind == "existing_llm_canonical"
    assert decision.location.span == TextSpan(170, 210)
    assert decision.location.exact_final_body_ocr_equality is False


def test_tex_repair_without_canonical_location_uses_approximate_anchor() -> None:
    decision = evaluate_selected_statement_case(
        _case(partial=_ocr(PARTIAL), existing=None)
    )
    assert decision.action == "repair_from_tex"
    assert decision.location.kind == "approximate_ocr_anchor"
    assert decision.location.exact_final_body_ocr_equality is False


def test_best_effort_projection_is_visible_to_the_challenger() -> None:
    case = _case(
        suffix="best-effort",
        partial=_ocr(PARTIAL),
        projection_status="best_effort",
        production_action="replace_from_tex",
        production_reason="recall-oriented TeX projection completed a linked partial body",
    )
    decision = evaluate_selected_statement_case(case)
    assert case.projected_tex_body == TEX
    assert case.production_repair is not None
    assert case.production_repair.tex_projection_status == "best_effort"
    assert decision.action == "repair_from_tex"


@pytest.mark.parametrize("failure", ["projection", "unsupported", "disagreement"])
def test_tex_repair_requires_faithful_projection(failure: str) -> None:
    kwargs: dict[str, object] = {"partial": _ocr(PARTIAL)}
    if failure == "projection":
        kwargs["projection"] = None
    elif failure == "unsupported":
        kwargs["unsupported"] = True
    else:
        kwargs["projection"] = "Completely unrelated projected statement."
    decision = evaluate_selected_statement_case(_case(**kwargs))  # type: ignore[arg-type]
    assert decision.action == "abstain_unsafe_or_ambiguous"


def test_credible_competing_occurrence_abstains() -> None:
    best = _ocr(PARTIAL, 100)
    runner = _ocr(PARTIAL, 900)
    decision = evaluate_selected_statement_case(_case(partial=best, runner=runner))
    assert decision.action == "abstain_unsafe_or_ambiguous"
    assert decision.occurrence_anchor is None


def test_selected_or_proof_span_crossing_abstains_but_adjacency_is_safe() -> None:
    partial = _ocr(PARTIAL, 100)
    blocked = evaluate_selected_statement_case(
        _case(partial=partial, protected=(TextSpan(110, 160),))
    )
    assert blocked.action == "abstain_unsafe_or_ambiguous"
    adjacent = evaluate_selected_statement_case(
        _case(partial=partial, protected=(TextSpan(partial.span.end, 300),))
    )
    assert adjacent.action == "repair_from_tex"


def test_neighbor_anchor_is_a_single_occurrence_ambiguity_fact() -> None:
    partial = _ocr(PARTIAL, 100)
    crossing = NeighborAnchor("proof-a", "proof", "predecessor", TextSpan(120, 200))
    decision = evaluate_selected_statement_case(
        _case(partial=partial, neighbors=(crossing,))
    )
    assert decision.action == "abstain_unsafe_or_ambiguous"


def test_directional_neighbors_and_existing_location_bound_partial_anchor() -> None:
    partial = _ocr(PARTIAL, 300)
    predecessor = NeighborAnchor(
        "selected-before", "selected_statement", "predecessor", TextSpan(100, 250)
    )
    successor = NeighborAnchor("proof-after", "proof", "successor", TextSpan(500, 600))
    bounded = evaluate_selected_statement_case(
        _case(
            partial=partial,
            existing=TextSpan(360, 390),
            neighbors=(predecessor, successor),
        )
    )
    assert bounded.action == "repair_from_tex"
    reversed_order = evaluate_selected_statement_case(
        _case(
            suffix="reversed",
            partial=partial,
            existing=TextSpan(360, 390),
            neighbors=(
                NeighborAnchor(
                    "bad-before",
                    "selected_statement",
                    "predecessor",
                    TextSpan(350, 450),
                ),
            ),
        )
    )
    assert reversed_order.action == "abstain_unsafe_or_ambiguous"
    far_from_selected_location = evaluate_selected_statement_case(
        _case(suffix="far", partial=partial, existing=TextSpan(900, 940))
    )
    assert far_from_selected_location.action == "abstain_unsafe_or_ambiguous"


def test_related_field_and_specialized_markup_remain_protected() -> None:
    related = evaluate_selected_statement_case(
        _case(partial=_ocr(PARTIAL), related=True)
    )
    assert related.action == "abstain_unsafe_or_ambiguous"
    markup = TEX + "\n```diagram\nunsafe\n```"
    specialized = evaluate_selected_statement_case(
        _case(
            partial=_ocr(PARTIAL),
            tex=markup,
            raw_tex=markup,
            projection=markup,
        )
    )
    assert specialized.action == "abstain_unsafe_or_ambiguous"


def test_explicit_operator_contradiction_remains_protected() -> None:
    suffix = (
        " This condition determines the unique endpoint used throughout the "
        "entire construction."
    )
    tex = r"For all $x \leq y$, the selected interval contains another point." + suffix
    ocr = r"For all $x \geq y$, the selected interval contains another point." + suffix
    decision = evaluate_selected_statement_case(
        _case(
            accepted=_ocr(ocr, tex_body=tex),
            tex=tex,
            raw_tex=tex,
            projection=tex,
            llm="For all x, the interval exists.",
            production_action="keep",
            production_reason="OCR candidate changes an explicit mathematical operator",
        )
    )
    assert decision.action == "abstain_unsafe_or_ambiguous"
    assert "operator" in decision.reason


def test_structural_presentation_commands_do_not_independently_veto() -> None:
    decision = evaluate_selected_statement_case(
        _case(partial=_ocr(PARTIAL), raw_tex=r"\textbf{" + TEX + "}")
    )
    assert decision.action == "repair_from_tex"


def test_missing_ocr_still_emits_one_deterministic_decision() -> None:
    case = _case(partial=None)
    first = evaluate_selected_statement_case(case)
    second = evaluate_selected_statement_case(case)
    assert first == second
    assert first.action == "abstain_unsafe_or_ambiguous"


def test_aggregate_branches_sources_and_reports_exact_review_confusion() -> None:
    ocr_case = _case(
        suffix="ocr",
        accepted=_ocr(TEX),
        production_action="replace_from_ocr",
        production_reason="one complete safe OCR statement span accepted",
    )
    tex_case = _case(
        suffix="tex",
        partial=_ocr(PARTIAL, 400),
        existing=TextSpan(460, 500),
        production_action="replace_from_tex",
        production_reason="recall-oriented TeX projection completed a linked partial body",
    )
    decisions = [
        evaluate_selected_statement_case(ocr_case),
        evaluate_selected_statement_case(tex_case),
    ]
    labels = [
        RepairReviewLabel(
            decision.case_id,
            "paper-a",
            "development",
            "complete",
            decision.action,
            decision.proposed_body_sha256,
        )
        for decision in decisions
    ]
    aggregate = aggregate_research_decisions([ocr_case, tex_case], decisions, labels)
    assert aggregate["branched_funnel"] == {
        "selected_identity": 2,
        "occurrence_anchored": 2,
        "material_llm_omission": 2,
        "complete_ocr_body": 1,
        "complete_tex_projection": 1,
        "local_safety": 2,
        "repair_from_ocr": 1,
        "repair_from_tex": 1,
        "proposed_whole_body_repair": 2,
    }
    assert aggregate["confusion"]["combined"]["true_positive"] == 2
    assert aggregate["confusion"]["combined"]["false_positive"] == 0
    assert aggregate["confusion"]["combined"]["recall"] is None
    assert aggregate["confusion"]["combined"]["proposal_conditioned"] is True
    assert aggregate["review"]["reviewed_proposed_count"] == 2
    assert aggregate["review"]["reviewed_nonproposed_count"] == 0
    assert aggregate["review"]["proposal_conditioned"] is True


def test_recall_requires_a_reviewed_nonproposal() -> None:
    proposed_case = _case(
        suffix="reviewed-proposal",
        accepted=_ocr(TEX),
        production_action="replace_from_ocr",
        production_reason="one complete safe OCR statement span accepted",
    )
    missed_case = _case(
        suffix="reviewed-nonproposal",
        accepted=_ocr(TEX),
        production_action="keep",
        production_reason="OCR candidate intersects protected content",
    )
    cases = (proposed_case, missed_case)
    decisions = tuple(evaluate_selected_statement_case(case) for case in cases)
    labels = tuple(
        RepairReviewLabel(
            case.case_id,
            case.paper_id,
            case.split,
            "complete",
            "repair_from_ocr",
            text_sha256(TEX),
        )
        for case in cases
    )
    aggregate = aggregate_research_decisions(cases, decisions, labels)
    combined = aggregate["confusion"]["combined"]
    assert combined["true_positive"] == 1
    assert combined["false_negative"] == 1
    assert combined["recall"] == 0.5
    assert combined["recall_available"] is True
    assert combined["proposal_conditioned"] is False
    assert combined["reviewed_proposed_count"] == 1
    assert combined["reviewed_nonproposed_count"] == 1
    tex = aggregate["confusion"]["tex"]
    assert tex["true_negative"] == 2
    assert tex["reviewed_proposed_count"] == 0
    assert tex["reviewed_nonproposed_count"] == 2
    assert tex["proposal_conditioned"] is False
    assert tex["recall"] is None
    assert tex["recall_available"] is False
    assert tex["recall_unavailable_reason"] == (
        "review labels contain no expected repairs"
    )


def test_complete_ocr_body_precedes_later_local_safety_abstention() -> None:
    case = _case(
        suffix="unsafe-accepted",
        accepted=_ocr(TEX),
        protected=(TextSpan(110, 120),),
        production_action="keep",
        production_reason="OCR candidate intersects protected content",
    )
    decision = evaluate_selected_statement_case(case)
    assert decision.occurrence_anchor is not None
    assert decision.occurrence_anchor.kind == "accepted_ocr_locator"
    assert decision.action == "abstain_unsafe_or_ambiguous"
    aggregate = aggregate_research_decisions((case,), (decision,))
    assert aggregate["branched_funnel"]["occurrence_anchored"] == 1
    assert aggregate["branched_funnel"]["complete_ocr_body"] == 1
    assert aggregate["branched_funnel"]["complete_tex_projection"] == 0
    assert aggregate["branched_funnel"]["local_safety"] == 0
    assert aggregate["branched_funnel"]["proposed_whole_body_repair"] == 0
    assert decision.to_payload()["replacement_body_authority"] == {
        "source": "ocr",
        "complete": True,
        "faithful": True,
    }


def test_ocr_equal_to_incomplete_llm_is_not_a_complete_replacement_body() -> None:
    retained = " ".join(["retained"] * 60)
    tex = retained + " missing final clause"
    case = _case(
        suffix="equal-incomplete",
        accepted=_ocr(retained, tex_body=tex),
        tex=tex,
        raw_tex=tex,
        projection=tex,
        llm=retained,
        production_action="keep",
        production_reason="LLM body already equals the accepted OCR body",
    )
    decision = evaluate_selected_statement_case(case)
    assert decision.material_omission is True
    assert decision.action == "abstain_unsafe_or_ambiguous"
    assert decision.to_payload()["replacement_body_authority"] == {
        "source": None,
        "complete": False,
        "faithful": False,
    }
    aggregate = aggregate_research_decisions((case,), (decision,))
    assert aggregate["branched_funnel"]["material_llm_omission"] == 1
    assert aggregate["branched_funnel"]["complete_ocr_body"] == 0
    assert aggregate["branched_funnel"]["local_safety"] == 0


def test_complete_tex_projection_precedes_later_local_safety_abstention() -> None:
    case = _case(
        suffix="unsafe-tex",
        partial=_ocr(PARTIAL),
        related=True,
    )
    decision = evaluate_selected_statement_case(case)
    assert decision.action == "abstain_unsafe_or_ambiguous"
    aggregate = aggregate_research_decisions((case,), (decision,))
    assert aggregate["branched_funnel"]["complete_ocr_body"] == 0
    assert aggregate["branched_funnel"]["complete_tex_projection"] == 1
    assert aggregate["branched_funnel"]["local_safety"] == 0
    assert aggregate["branched_funnel"]["proposed_whole_body_repair"] == 0
    assert decision.to_payload()["replacement_body_authority"] == {
        "source": "tex",
        "complete": True,
        "faithful": True,
    }


def test_labels_must_reference_the_exact_known_case_paper_and_split() -> None:
    case = _case(partial=_ocr(PARTIAL))
    decision = evaluate_selected_statement_case(case)
    unknown = RepairReviewLabel(
        "unknown-case-id",
        case.paper_id,
        case.split,
        "complete",
        decision.action,
        decision.proposed_body_sha256,
    )
    with pytest.raises(ValueError, match="unknown case"):
        aggregate_research_decisions((case,), (decision,), (unknown,))
    wrong_paper = RepairReviewLabel(
        case.case_id,
        "paper-b",
        case.split,
        "complete",
        decision.action,
        decision.proposed_body_sha256,
    )
    with pytest.raises(ValueError, match="paper/split"):
        aggregate_research_decisions((case,), (decision,), (wrong_paper,))


def test_source_swap_counts_as_ocr_false_positive_and_tex_false_negative() -> None:
    case = _case(
        suffix="source-swap",
        accepted=_ocr(TEX),
        production_action="replace_from_ocr",
        production_reason="one complete safe OCR statement span accepted",
    )
    decision = evaluate_selected_statement_case(case)
    label = RepairReviewLabel(
        case.case_id,
        case.paper_id,
        case.split,
        "complete",
        "repair_from_tex",
        text_sha256(TEX),
    )
    aggregate = aggregate_research_decisions((case,), (decision,), (label,))
    assert aggregate["confusion"]["ocr"]["false_positive"] == 1
    assert aggregate["confusion"]["ocr"]["false_negative"] == 0
    assert aggregate["confusion"]["tex"]["false_positive"] == 0
    assert aggregate["confusion"]["tex"]["false_negative"] == 1


def test_seed_to_decision_coverage_is_explicit() -> None:
    case = _case(partial=_ocr(PARTIAL))
    decision = evaluate_selected_statement_case(case)
    aggregate = aggregate_research_decisions(
        (case,), (decision,), expected_seed_count=2
    )
    assert aggregate["seed_to_decision_coverage"] == {
        "seed_count": 2,
        "case_count": 1,
        "decision_count": 1,
        "missing_case_count": 1,
        "missing_decision_count": 1,
        "complete": False,
    }


def _manifest() -> RepairEvaluationManifest:
    return RepairEvaluationManifest(
        "fixture-corpus",
        (ArtifactDigest("input.json", "fixture", "a" * 64),),
        (("runner", "fixture"),),
        ("selected identity",),
        ("no mutation",),
        ("paper-a",),
        (),
        ("paper-a",),
    )


def test_manifest_rejects_paper_leakage() -> None:
    with pytest.raises(ValueError, match="paper-disjoint"):
        RepairEvaluationManifest("bad", (), (), (), (), ("same",), ("same",), ())


def test_writer_is_byte_stable_semantically_digested_and_outside_inputs(
    tmp_path: Path,
) -> None:
    case = _case(partial=_ocr(PARTIAL))
    decision = evaluate_selected_statement_case(case)
    label = RepairReviewLabel(
        case.case_id,
        case.paper_id,
        case.split,
        "complete",
        decision.action,
        decision.proposed_body_sha256,
    )
    for name in ("first", "second"):
        write_repair_evaluation(
            output_dir=tmp_path / name,
            input_roots=(tmp_path / "immutable",),
            manifest=_manifest(),
            cases=(case,),
            decisions=(decision,),
            labels=(label,),
            review_queue=(),
            reproduction_command="python -m fixture",
        )
    first = tmp_path / "first"
    second = tmp_path / "second"
    assert {path.name: path.read_bytes() for path in first.iterdir()} == {
        path.name: path.read_bytes() for path in second.iterdir()
    }
    aggregate = json.loads((first / "aggregate.json").read_text())
    assert len(aggregate["semantic_sha256"]) == 64
    sums = (first / "SHA256SUMS").read_text()
    for line in sums.splitlines():
        digest, filename = line.split("  ")
        assert hashlib.sha256((first / filename).read_bytes()).hexdigest() == digest
    with pytest.raises(ValueError, match="outside immutable"):
        write_repair_evaluation(
            output_dir=tmp_path / "immutable" / "output",
            input_roots=(tmp_path / "immutable",),
            manifest=_manifest(),
            cases=(case,),
            decisions=(decision,),
            labels=(label,),
            review_queue=(),
            reproduction_command="fixture",
        )
