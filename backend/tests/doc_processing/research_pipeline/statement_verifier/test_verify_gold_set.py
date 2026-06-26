import json
import subprocess
import sys
import tempfile
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path

from doc_processing.research_pipeline.s06_analysis.statement_verifier.engine import (
    verify_paper,
)
from doc_processing.research_pipeline.s06_analysis.statement_verifier.types import (
    ParseabilityError,
    ThresholdConfig,
)
from doc_processing.research_pipeline.s06_analysis.statement_verifier.io import (
    load_candidates,
    load_gold_paper,
)
from doc_processing.research_pipeline.s06_analysis.statement_verifier.match import (
    compare_paper,
)
from doc_processing.research_pipeline.s06_analysis.statement_verifier.recovery import (
    reorder_recovery,
)
from doc_processing.latex_utils.statements.normalization import normalize_statement_text
from doc_processing.research_pipeline.s06_analysis.statement_verifier.policy_eval import (
    LoadedPaper,
    Profile,
    evaluate_profile,
)
from doc_processing.research_pipeline.s06_analysis.statement_verifier.report import (
    compute_verification_statuses,
    resolve_report_path,
    summarize_matches,
)
from doc_processing.matching.scoring import (
    CompositeWeights,
    composite_upper_bound,
    score_statements,
)
from doc_processing.research_pipeline.s06_analysis.statement_verifier.types import (
    Candidate,
    CandidateReport,
    CoverageMetrics,
    GoldStatement,
    MatchResult,
    tokenize_norm,
)


class VerifyGoldSetTests(unittest.TestCase):
    def _paper_paths(self, root: Path, bucket: str, paper_id: str) -> tuple[Path, Path]:
        data_paper_dir = root / "data" / bucket / paper_id
        llm_output_dir = root / "processed_output" / bucket / paper_id / "llm_output"
        data_paper_dir.mkdir(parents=True, exist_ok=True)
        llm_output_dir.mkdir(parents=True, exist_ok=True)
        return data_paper_dir, llm_output_dir

    def _write_statements(
        self, data_paper_dir: Path, paper_id: str, statements: list[dict]
    ) -> Path:
        path = data_paper_dir / "statements.json"
        payload = {
            "paper_id": paper_id,
            "source_files": [f"{paper_id}.tex"],
            "statements": statements,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    def _write_llm_part(
        self, llm_output_dir: Path, paper_id: str, part_num: int, response: object
    ) -> None:
        path = llm_output_dir / f"{paper_id}_part_{part_num:03d}.json"
        payload = {
            "source_file": "dummy.md",
            "model": "dummy",
            "reasoning": [],
            "response": response,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _mk_gold(self, idx: int, statement_type: str, text: str) -> GoldStatement:
        norm = normalize_statement_text(text)
        return GoldStatement(
            index=idx,
            statement_type=statement_type,
            content_raw=text,
            content_norm=norm,
            tokens=tokenize_norm(norm),
            norm_len=len(norm),
            label=None,
            line_number=None,
        )

    def _mk_candidate(self, idx: int, statement_type: str, text: str) -> Candidate:
        norm = normalize_statement_text(text)
        return Candidate(
            global_index=idx,
            statement_type=statement_type,
            statement_raw=text,
            statement_norm=norm,
            tokens=tokenize_norm(norm),
            norm_len=len(norm),
            part_file="part_001.json",
            part_number=1,
            index_in_part=idx,
        )

    def _candidate_report(self) -> CandidateReport:
        return CandidateReport(
            part_file="part_001.json",
            part_number=1,
            index_in_part=0,
            global_index=0,
            type="definition",
            excerpt="alpha beta gamma",
            metrics={},
        )

    def _coverage_metrics(self) -> CoverageMetrics:
        return CoverageMetrics(
            token_recall=1.0,
            token_precision=1.0,
            accepted_by="coverage_tier",
        )

    def _mk_match(self, result: str, match_quality: str = "none") -> MatchResult:
        best_same_type_candidate = (
            self._candidate_report() if result in ("matched", "covered") else None
        )
        coverage_metrics = self._coverage_metrics() if result == "covered" else None
        return MatchResult(
            gold_index=1,
            gold_type="definition",
            gold_label=None,
            gold_line_number=1,
            gold_excerpt="alpha beta gamma",
            result=result,
            reason=f"test_{result}",
            match_quality=match_quality,
            coverage_metrics=coverage_metrics,
            recovered_out_of_window=False,
            best_same_type_candidate=best_same_type_candidate,
            best_cross_type_candidate=None,
        )

    def test_match_result_rejects_matched_without_same_type_candidate(self) -> None:
        with self.assertRaisesRegex(ValueError, "requires best_same_type_candidate"):
            MatchResult(
                gold_index=1,
                gold_type="definition",
                gold_label=None,
                gold_line_number=1,
                gold_excerpt="alpha beta gamma",
                result="matched",
                reason="test",
                match_quality="exact",
                coverage_metrics=None,
                recovered_out_of_window=False,
                best_same_type_candidate=None,
                best_cross_type_candidate=None,
            )

    def test_match_result_rejects_covered_without_coverage_metrics(self) -> None:
        with self.assertRaisesRegex(ValueError, "requires coverage_metrics"):
            MatchResult(
                gold_index=1,
                gold_type="definition",
                gold_label=None,
                gold_line_number=1,
                gold_excerpt="alpha beta gamma",
                result="covered",
                reason="test",
                match_quality="covered",
                coverage_metrics=None,
                recovered_out_of_window=False,
                best_same_type_candidate=self._candidate_report(),
                best_cross_type_candidate=None,
            )

    def test_match_result_rejects_missing_with_non_none_match_quality(self) -> None:
        with self.assertRaisesRegex(ValueError, "requires match_quality='none'"):
            MatchResult(
                gold_index=1,
                gold_type="definition",
                gold_label=None,
                gold_line_number=1,
                gold_excerpt="alpha beta gamma",
                result="missing",
                reason="test",
                match_quality="exact",
                coverage_metrics=None,
                recovered_out_of_window=False,
                best_same_type_candidate=None,
                best_cross_type_candidate=None,
            )

    def test_equivalent_theorem_formatting_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paper_id = "9999.00001"
            data_dir, llm_output_dir = self._paper_paths(root, "1-100", paper_id)
            statements_path = self._write_statements(
                data_dir,
                paper_id,
                [
                    {
                        "type": "theorem",
                        "label": None,
                        "statement": (
                            "For $n\\ge 1$, we have "
                            "\\begin{displaymath}\\mathrm{bel}_{n}=x^{n}.\\end{displaymath}"
                        ),
                        "line_number": 12,
                    }
                ],
            )
            self._write_llm_part(
                llm_output_dir,
                paper_id,
                1,
                [
                    {
                        "type": "Theorem",
                        "statement": "For n>=1, we have $$ bel_n = x^n $$.",
                    }
                ],
            )

            report = verify_paper(
                paper_id=paper_id,
                statements_path=statements_path,
                processed_dir=root / "processed_output",
                cfg=ThresholdConfig.from_preset("balanced"),
                lookahead=120,
                report_name="verification_report.json",
            )
            self.assertEqual(report["status"], "pass")
            self.assertEqual(report["summary"]["matched_full"], 1)

    def test_default_composite_scores_rank_exact_and_reordered_candidates(self) -> None:
        exact = score_statements(
            normalize_statement_text("alpha beta gamma delta epsilon"),
            normalize_statement_text("alpha beta gamma delta epsilon"),
        )
        reordered = score_statements(
            normalize_statement_text("alpha beta gamma delta epsilon"),
            normalize_statement_text("gamma delta epsilon alpha beta"),
        )
        noisy = score_statements(
            normalize_statement_text("alpha beta gamma delta epsilon"),
            normalize_statement_text("alpha beta unrelated unrelated"),
        )

        self.assertEqual(exact.composite, 100.0)
        self.assertGreater(reordered.composite, noisy.composite)
        self.assertLess(reordered.composite, exact.composite)
        self.assertEqual(reordered.token_recall, 1.0)
        self.assertLess(noisy.token_precision, reordered.token_precision)

    def test_alternate_composite_weights_preserve_upper_bound_invariants(self) -> None:
        weights = CompositeWeights(token_set=0.60, token_ratio=0.20, partial=0.20)
        reordered_quick = score_statements(
            normalize_statement_text("alpha beta gamma delta epsilon"),
            normalize_statement_text("gamma delta epsilon alpha beta"),
            include_partial=False,
            composite_weights=weights,
        )
        reordered_full = score_statements(
            normalize_statement_text("alpha beta gamma delta epsilon"),
            normalize_statement_text("gamma delta epsilon alpha beta"),
            composite_weights=weights,
        )
        exact_quick = score_statements(
            normalize_statement_text("alpha beta gamma"),
            normalize_statement_text("alpha beta gamma"),
            include_partial=False,
            composite_weights=weights,
        )
        exact_full = score_statements(
            normalize_statement_text("alpha beta gamma"),
            normalize_statement_text("alpha beta gamma"),
            composite_weights=weights,
        )

        self.assertGreater(
            composite_upper_bound(reordered_quick, composite_weights=weights),
            reordered_full.composite,
        )
        self.assertEqual(
            composite_upper_bound(exact_quick, composite_weights=weights),
            exact_full.composite,
        )

    def test_invalid_composite_weights_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            CompositeWeights(token_set=0.50, token_ratio=0.50, partial=0.50)
        with self.assertRaises(ValueError):
            CompositeWeights(token_set=1.10, token_ratio=-0.10, partial=0.0)

    def test_report_helpers_share_summary_status_and_config_metadata(self) -> None:
        summary = summarize_matches(
            [self._mk_match("covered", match_quality="covered")],
            output_total=5,
            output_files=2,
            parse_errors=1,
            skipped_candidates=3,
        )

        self.assertEqual(summary.matched_covered, 1)
        self.assertEqual(summary.output_total, 5)
        self.assertEqual(summary.output_files, 2)
        self.assertEqual(summary.parse_errors, 1)
        self.assertEqual(summary.skipped_candidates, 3)
        self.assertEqual(
            compute_verification_statuses(summary, accept_covered=False),
            ("fail", "pass"),
        )
        self.assertEqual(
            compute_verification_statuses(summary, accept_covered=True),
            ("pass", "pass"),
        )

    def test_summarize_matches_rejects_unknown_match_result(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unknown match result"):
            summarize_matches([self._mk_match("matced")])  # type: ignore[arg-type]

    def test_resolve_report_path_supports_processed_root_and_bucket_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            processed_root = root / "processed_output"
            paper_dir = processed_root / "201-300" / "2012.40009"
            (paper_dir / "llm_output").mkdir(parents=True, exist_ok=True)
            bucket_dir = paper_dir.parent
            statements_path = (
                root / "data" / "201-300" / "2012.40009" / "statements.json"
            )
            statements_path.parent.mkdir(parents=True, exist_ok=True)
            statements_path.write_text('{"statements": []}', encoding="utf-8")

            expected = paper_dir / "llm_output" / "verification_report.json"
            self.assertEqual(
                resolve_report_path(
                    "2012.40009",
                    statements_path,
                    processed_root,
                    [],
                    "verification_report.json",
                ),
                expected,
            )
            self.assertEqual(
                resolve_report_path(
                    "2012.40009",
                    statements_path,
                    bucket_dir,
                    [],
                    "verification_report.json",
                ),
                expected,
            )

    def test_resolve_report_path_does_not_create_default_parent(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            statements_path = (
                root / "data" / "201-300" / "2012.40009" / "statements.json"
            )
            statements_path.parent.mkdir(parents=True, exist_ok=True)
            statements_path.write_text('{"statements": []}', encoding="utf-8")

            report_path = resolve_report_path(
                "2012.40009",
                statements_path,
                root / "processed_output",
                [],
                "verification_report.json",
            )

            self.assertEqual(
                report_path,
                root
                / "processed_output"
                / "201-300"
                / "2012.40009"
                / "llm_output"
                / "verification_report.json",
            )
            self.assertFalse(report_path.parent.exists())

    def test_gold_statement_and_proof_schema_matches_on_statement_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paper_id = "9999.00001a"
            data_dir, llm_output_dir = self._paper_paths(root, "1-100", paper_id)
            statements_path = self._write_statements(
                data_dir,
                paper_id,
                [
                    {
                        "type": "lemma",
                        "label": "L1",
                        "statement": "Lemma statement text.",
                        "proof": "\\begin{proof}This proof text should not be part of matching.\\end{proof}",
                        "line_number": 7,
                    }
                ],
            )
            self._write_llm_part(
                llm_output_dir,
                paper_id,
                1,
                [{"type": "lemma", "statement": "Lemma statement text."}],
            )

            report = verify_paper(
                paper_id=paper_id,
                statements_path=statements_path,
                processed_dir=root / "processed_output",
                cfg=ThresholdConfig.from_preset("balanced"),
                lookahead=120,
                report_name="verification_report.json",
            )
            self.assertEqual(report["status"], "pass")
            self.assertEqual(report["summary"]["matched_full"], 1)

    def test_truncated_statement_fails_as_truncated_like(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paper_id = "9999.00002"
            data_dir, llm_output_dir = self._paper_paths(root, "1-100", paper_id)
            long_stmt = (
                "For n we have alpha beta gamma delta epsilon zeta eta theta iota "
                "kappa lambda mu nu xi omicron pi rho sigma tau."
            )
            statements_path = self._write_statements(
                data_dir,
                paper_id,
                [
                    {
                        "type": "theorem",
                        "label": None,
                        "statement": long_stmt,
                        "line_number": 3,
                    }
                ],
            )
            self._write_llm_part(
                llm_output_dir,
                paper_id,
                1,
                [
                    {
                        "type": "theorem",
                        "statement": "For n we have alpha beta gamma delta epsilon zeta eta.",
                    }
                ],
            )

            report = verify_paper(
                paper_id=paper_id,
                statements_path=statements_path,
                processed_dir=root / "processed_output",
                cfg=ThresholdConfig.from_preset("balanced"),
                lookahead=120,
                report_name="verification_report.json",
            )
            self.assertEqual(report["status"], "fail")
            self.assertEqual(report["summary"]["truncated_like"], 1)

    def test_compare_paper_threads_alternate_composite_weights(self) -> None:
        gold = self._mk_gold(1, "theorem", "alpha beta gamma delta epsilon")
        candidate = self._mk_candidate(0, "theorem", "gamma delta epsilon alpha beta")
        cfg = ThresholdConfig.from_preset(
            "balanced",
            min_composite=95.0,
            min_token_set=90.0,
            min_partial=75.0,
            min_len_ratio=0.90,
            cov_min_composite=101.0,
        )

        default_matches = compare_paper(
            [gold],
            [candidate],
            cfg,
            lookahead=120,
            selection="earliest_acceptable",
            reorder_recovery_enabled=False,
            accept_covered=False,
            include_diagnostics=True,
        )
        weighted_matches = compare_paper(
            [gold],
            [candidate],
            cfg,
            lookahead=120,
            selection="earliest_acceptable",
            reorder_recovery_enabled=False,
            accept_covered=False,
            include_diagnostics=True,
            composite_weights=CompositeWeights(0.60, 0.20, 0.20),
        )

        self.assertEqual(default_matches[0].result, "missing")
        self.assertEqual(weighted_matches[0].result, "matched")

    def test_missing_statement_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paper_id = "9999.00003"
            data_dir, llm_output_dir = self._paper_paths(root, "1-100", paper_id)
            statements_path = self._write_statements(
                data_dir,
                paper_id,
                [
                    {
                        "type": "theorem",
                        "label": None,
                        "statement": "A full theorem statement.",
                        "line_number": 5,
                    }
                ],
            )
            self._write_llm_part(llm_output_dir, paper_id, 1, [])

            report = verify_paper(
                paper_id=paper_id,
                statements_path=statements_path,
                processed_dir=root / "processed_output",
                cfg=ThresholdConfig.from_preset("balanced"),
                lookahead=120,
                report_name="verification_report.json",
            )
            self.assertEqual(report["status"], "fail")
            self.assertEqual(report["summary"]["missing"], 1)

    def test_wrong_type_with_strong_text_is_type_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paper_id = "9999.00004"
            data_dir, llm_output_dir = self._paper_paths(root, "1-100", paper_id)
            text = "For all n, this exact expression is true."
            statements_path = self._write_statements(
                data_dir,
                paper_id,
                [
                    {
                        "type": "theorem",
                        "label": None,
                        "statement": text,
                        "line_number": 1,
                    }
                ],
            )
            self._write_llm_part(
                llm_output_dir,
                paper_id,
                1,
                [{"type": "proposition", "statement": text}],
            )

            report = verify_paper(
                paper_id=paper_id,
                statements_path=statements_path,
                processed_dir=root / "processed_output",
                cfg=ThresholdConfig.from_preset("balanced"),
                lookahead=120,
                report_name="verification_report.json",
            )
            self.assertEqual(report["status"], "fail")
            self.assertEqual(report["summary"]["type_mismatch_only"], 1)

    def test_part2_match_passes_with_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paper_id = "9999.00005"
            data_dir, llm_output_dir = self._paper_paths(root, "1-100", paper_id)
            statements_path = self._write_statements(
                data_dir,
                paper_id,
                [
                    {
                        "type": "theorem",
                        "label": None,
                        "statement": "This theorem appears in the later part file.",
                        "line_number": 10,
                    }
                ],
            )
            self._write_llm_part(
                llm_output_dir,
                paper_id,
                1,
                [
                    {
                        "type": "theorem",
                        "statement": "Unrelated theorem text in part one.",
                    }
                ],
            )
            self._write_llm_part(
                llm_output_dir,
                paper_id,
                2,
                [
                    {
                        "type": "theorem",
                        "statement": "This theorem appears in the later part file.",
                    }
                ],
            )

            report = verify_paper(
                paper_id=paper_id,
                statements_path=statements_path,
                processed_dir=root / "processed_output",
                cfg=ThresholdConfig.from_preset("balanced"),
                lookahead=1,
                report_name="verification_report.json",
            )
            self.assertEqual(report["status"], "pass")
            self.assertTrue(report["matches"][0]["recovered_out_of_window"])

    def test_empty_gold_and_empty_output_is_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paper_id = "9999.00006"
            data_dir, llm_output_dir = self._paper_paths(root, "1-100", paper_id)
            statements_path = self._write_statements(data_dir, paper_id, [])
            self._write_llm_part(llm_output_dir, paper_id, 1, [])

            report = verify_paper(
                paper_id=paper_id,
                statements_path=statements_path,
                processed_dir=root / "processed_output",
                cfg=ThresholdConfig.from_preset("balanced"),
                lookahead=120,
                report_name="verification_report.json",
            )
            self.assertEqual(report["status"], "pass")
            self.assertEqual(report["summary"]["gold_total"], 0)
            self.assertEqual(report["summary"]["output_total"], 0)

    def test_verify_paper_creates_report_parent_before_write(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paper_id = "9999.00006b"
            data_dir, llm_output_dir = self._paper_paths(root, "1-100", paper_id)
            statements_path = self._write_statements(data_dir, paper_id, [])
            self._write_llm_part(llm_output_dir, paper_id, 1, [])

            report = verify_paper(
                paper_id=paper_id,
                statements_path=statements_path,
                processed_dir=root / "processed_output",
                cfg=ThresholdConfig.from_preset("balanced"),
                lookahead=120,
                report_name="nested/verification_report.json",
            )

            report_path = llm_output_dir / "nested" / "verification_report.json"
            self.assertEqual(report["report_path"], str(report_path))
            self.assertTrue(report_path.is_file())

    def test_missing_llm_output_directory_fails_fast(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paper_id = "9999.00007"
            data_dir = root / "data" / "1-100" / paper_id
            data_dir.mkdir(parents=True, exist_ok=True)
            statements_path = self._write_statements(
                data_dir,
                paper_id,
                [
                    {
                        "type": "theorem",
                        "label": None,
                        "statement": "Needed theorem statement.",
                        "line_number": 8,
                    }
                ],
            )
            # No llm_output files created.

            with self.assertRaises(ParseabilityError) as ctx:
                verify_paper(
                    paper_id=paper_id,
                    statements_path=statements_path,
                    processed_dir=root / "processed_output",
                    cfg=ThresholdConfig.from_preset("balanced"),
                    lookahead=120,
                    report_name="verification_report.json",
                )
            self.assertIn(
                "Missing llm_output directory", ctx.exception.errors[0]["error"]
            )

    def test_processed_dir_accepts_bucket_or_root_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paper_id = "9999.00013"
            data_dir, llm_output_dir = self._paper_paths(root, "1-100", paper_id)
            statements_path = self._write_statements(
                data_dir,
                paper_id,
                [
                    {
                        "type": "theorem",
                        "label": None,
                        "statement": "Exact theorem statement.",
                        "line_number": 9,
                    }
                ],
            )
            self._write_llm_part(
                llm_output_dir,
                paper_id,
                1,
                [{"type": "theorem", "statement": "Exact theorem statement."}],
            )

            for processed_dir in (
                root / "processed_output",
                root / "processed_output" / "1-100",
            ):
                report = verify_paper(
                    paper_id=paper_id,
                    statements_path=statements_path,
                    processed_dir=processed_dir,
                    cfg=ThresholdConfig.from_preset("balanced"),
                    lookahead=120,
                    report_name=f"verification_report_{processed_dir.name}.json",
                )
                self.assertEqual(report["status"], "pass")
                self.assertEqual(report["summary"]["matched_exact"], 1)

    def test_parse_error_fails_fast_before_scoring(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paper_id = "9999.00008"
            data_dir, llm_output_dir = self._paper_paths(root, "1-100", paper_id)
            text = "A theorem that is still covered despite one bad output file."
            statements_path = self._write_statements(
                data_dir,
                paper_id,
                [
                    {
                        "type": "theorem",
                        "label": None,
                        "statement": text,
                        "line_number": 4,
                    }
                ],
            )
            bad_file = llm_output_dir / f"{paper_id}_part_001.json"
            bad_file.write_text("{invalid json", encoding="utf-8")
            self._write_llm_part(
                llm_output_dir, paper_id, 2, [{"type": "theorem", "statement": text}]
            )

            with self.assertRaises(ParseabilityError):
                verify_paper(
                    paper_id=paper_id,
                    statements_path=statements_path,
                    processed_dir=root / "processed_output",
                    cfg=ThresholdConfig.from_preset("balanced"),
                    lookahead=120,
                    report_name="verification_report.json",
                )

    def test_non_part_json_artifact_in_model_dir_is_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paper_id = "9999.00008b"
            data_dir, llm_output_dir = self._paper_paths(root, "1-100", paper_id)
            statements_path = self._write_statements(
                data_dir,
                paper_id,
                [
                    {
                        "type": "theorem",
                        "label": None,
                        "statement": "Exact theorem statement.",
                        "line_number": 4,
                    }
                ],
            )

            model_dir = llm_output_dir / "model_a"
            model_dir.mkdir(parents=True, exist_ok=True)
            part_file = model_dir / f"{paper_id}_part_001.json"
            part_payload = {
                "source_file": "dummy.md",
                "model": "model_a",
                "reasoning": [],
                "response": [
                    {"type": "theorem", "statement": "Exact theorem statement."}
                ],
            }
            part_file.write_text(json.dumps(part_payload, indent=2), encoding="utf-8")
            (model_dir / "resolved_statements.json").write_text(
                "{not valid json", encoding="utf-8"
            )

            report = verify_paper(
                paper_id=paper_id,
                statements_path=statements_path,
                processed_dir=root / "processed_output",
                cfg=ThresholdConfig.from_preset("balanced"),
                lookahead=120,
                report_name="verification_report.json",
            )
            self.assertEqual(report["status"], "pass")
            self.assertEqual(report["summary"]["matched_exact"], 1)

    def test_covered_match_is_reported_separately_from_exact(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paper_id = "9999.00009"
            data_dir, llm_output_dir = self._paper_paths(root, "1-100", paper_id)
            statements_path = self._write_statements(
                data_dir,
                paper_id,
                [
                    {
                        "type": "definition",
                        "label": None,
                        "statement": "alpha beta gamma delta epsilon zeta eta theta",
                        "line_number": 11,
                    }
                ],
            )
            self._write_llm_part(
                llm_output_dir,
                paper_id,
                1,
                [
                    {
                        "type": "Definition",
                        "statement": "theta eta zeta epsilon delta gamma beta alpha iota kappa lambda mu",
                    }
                ],
            )

            report = verify_paper(
                paper_id=paper_id,
                statements_path=statements_path,
                processed_dir=root / "processed_output",
                cfg=ThresholdConfig.from_preset("balanced"),
                lookahead=120,
                report_name="verification_report.json",
            )

            self.assertEqual(report["status"], "fail")  # strict
            self.assertEqual(report["status_strict"], "fail")
            self.assertEqual(report["status_coverage"], "pass")
            self.assertEqual(report["summary"]["matched_exact"], 0)
            self.assertEqual(report["summary"]["matched_covered"], 1)
            self.assertEqual(report["summary"]["matched_total"], 1)
            self.assertEqual(report["summary"]["unmatched_total"], 0)
            self.assertEqual(report["matches"][0]["match_quality"], "covered")
            self.assertEqual(
                report["matches"][0]["coverage_metrics"]["accepted_by"], "coverage_tier"
            )

    def test_policy_eval_accept_covered_uses_shared_status_logic(self) -> None:
        paper = LoadedPaper(
            paper_id="9999.10050",
            gold=[
                self._mk_gold(
                    1, "definition", "alpha beta gamma delta epsilon zeta eta theta"
                )
            ],
            candidates=[
                self._mk_candidate(
                    0,
                    "definition",
                    "theta eta zeta epsilon delta gamma beta alpha iota kappa lambda mu",
                )
            ],
            output_files=1,
            skipped_candidates=0,
        )

        failing = evaluate_profile(
            [paper],
            Profile(
                name="balanced_disallow_covered",
                strictness="balanced",
                accept_covered=False,
                reorder_recovery=False,
            ),
            lookahead=120,
            selection="earliest_acceptable",
            include_diagnostics=True,
        )
        passing = evaluate_profile(
            [paper],
            Profile(
                name="balanced_allow_covered",
                strictness="balanced",
                accept_covered=True,
                reorder_recovery=False,
            ),
            lookahead=120,
            selection="earliest_acceptable",
            include_diagnostics=True,
        )

        self.assertEqual(failing["summary"]["pass"], 0)
        self.assertEqual(failing["summary"]["fail"], 1)
        self.assertEqual(failing["paper_summaries"][paper.paper_id]["status"], "fail")
        self.assertEqual(
            failing["paper_summaries"][paper.paper_id]["matched_covered"], 1
        )
        self.assertFalse(failing["config"]["accept_covered"])

        self.assertEqual(passing["summary"]["pass"], 1)
        self.assertEqual(passing["summary"]["fail"], 0)
        self.assertEqual(passing["paper_summaries"][paper.paper_id]["status"], "pass")
        self.assertEqual(
            passing["paper_summaries"][paper.paper_id]["matched_covered"], 1
        )
        self.assertTrue(passing["config"]["accept_covered"])

    def test_lenient_default_accepts_covered(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paper_id = "9999.00014"
            data_dir, llm_output_dir = self._paper_paths(root, "1-100", paper_id)
            statements_path = self._write_statements(
                data_dir,
                paper_id,
                [
                    {
                        "type": "definition",
                        "label": None,
                        "statement": "alpha beta gamma delta epsilon zeta eta theta",
                        "line_number": 11,
                    }
                ],
            )
            self._write_llm_part(
                llm_output_dir,
                paper_id,
                1,
                [
                    {
                        "type": "definition",
                        "statement": "theta eta zeta epsilon delta gamma beta alpha iota kappa lambda mu",
                    }
                ],
            )

            report = verify_paper(
                paper_id=paper_id,
                statements_path=statements_path,
                processed_dir=root / "processed_output",
                cfg=ThresholdConfig.from_preset("lenient"),
                strictness="lenient",
                lookahead=120,
                report_name="verification_report.json",
            )

            self.assertEqual(report["status"], "pass")
            self.assertEqual(report["status_strict"], "pass")
            self.assertEqual(report["status_coverage"], "pass")
            self.assertEqual(report["summary"]["matched_exact"], 0)
            self.assertEqual(report["summary"]["matched_covered"], 1)
            self.assertTrue(report["config"]["accept_covered"])

    def test_lenient_no_accept_covered_forces_fail(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paper_id = "9999.00015"
            data_dir, llm_output_dir = self._paper_paths(root, "1-100", paper_id)
            statements_path = self._write_statements(
                data_dir,
                paper_id,
                [
                    {
                        "type": "definition",
                        "label": None,
                        "statement": "alpha beta gamma delta epsilon zeta eta theta",
                        "line_number": 11,
                    }
                ],
            )
            self._write_llm_part(
                llm_output_dir,
                paper_id,
                1,
                [
                    {
                        "type": "definition",
                        "statement": "theta eta zeta epsilon delta gamma beta alpha iota kappa lambda mu",
                    }
                ],
            )

            report = verify_paper(
                paper_id=paper_id,
                statements_path=statements_path,
                processed_dir=root / "processed_output",
                cfg=ThresholdConfig.from_preset("lenient"),
                strictness="lenient",
                lookahead=120,
                report_name="verification_report.json",
                accept_covered=False,
            )

            self.assertEqual(report["status"], "fail")
            self.assertEqual(report["status_strict"], "fail")
            self.assertEqual(report["status_coverage"], "pass")
            self.assertEqual(report["summary"]["matched_covered"], 1)
            self.assertFalse(report["config"]["accept_covered"])

    def test_accept_covered_prefers_earlier_covered_over_later_strict(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paper_id = "9999.00023"
            data_dir, llm_output_dir = self._paper_paths(root, "1-100", paper_id)
            statements_path = self._write_statements(
                data_dir,
                paper_id,
                [
                    {
                        "type": "theorem",
                        "label": "T1",
                        "statement": "alpha beta gamma delta epsilon zeta eta theta",
                        "line_number": 1,
                    },
                    {
                        "type": "theorem",
                        "label": "T2",
                        "statement": "omega psi chi phi",
                        "line_number": 2,
                    },
                ],
            )
            self._write_llm_part(
                llm_output_dir,
                paper_id,
                1,
                [
                    {
                        "type": "theorem",
                        "statement": "theta eta zeta epsilon delta gamma beta alpha iota kappa lambda mu",
                    },
                    {"type": "theorem", "statement": "omega psi chi phi"},
                    {
                        "type": "theorem",
                        "statement": "alpha beta gamma delta epsilon zeta eta theta",
                    },
                ],
            )

            report = verify_paper(
                paper_id=paper_id,
                statements_path=statements_path,
                processed_dir=root / "processed_output",
                cfg=ThresholdConfig.from_preset("balanced"),
                lookahead=120,
                report_name="verification_report.json",
                accept_covered=True,
                reorder_recovery=False,
            )

            self.assertEqual(report["status"], "pass")
            self.assertEqual(report["summary"]["matched_exact"], 1)
            self.assertEqual(report["summary"]["matched_covered"], 1)
            self.assertEqual(report["summary"]["missing"], 0)
            self.assertEqual(report["matches"][0]["result"], "covered")
            self.assertEqual(
                report["matches"][0]["best_same_type_candidate"]["global_index"], 0
            )

    def test_strict_first_unchanged_when_accept_covered_false(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paper_id = "9999.00024"
            data_dir, llm_output_dir = self._paper_paths(root, "1-100", paper_id)
            statements_path = self._write_statements(
                data_dir,
                paper_id,
                [
                    {
                        "type": "theorem",
                        "label": "T1",
                        "statement": "alpha beta gamma delta epsilon zeta eta theta",
                        "line_number": 1,
                    },
                    {
                        "type": "theorem",
                        "label": "T2",
                        "statement": "omega psi chi phi",
                        "line_number": 2,
                    },
                ],
            )
            self._write_llm_part(
                llm_output_dir,
                paper_id,
                1,
                [
                    {
                        "type": "theorem",
                        "statement": "theta eta zeta epsilon delta gamma beta alpha iota kappa lambda mu",
                    },
                    {"type": "theorem", "statement": "omega psi chi phi"},
                    {
                        "type": "theorem",
                        "statement": "alpha beta gamma delta epsilon zeta eta theta",
                    },
                ],
            )

            report = verify_paper(
                paper_id=paper_id,
                statements_path=statements_path,
                processed_dir=root / "processed_output",
                cfg=ThresholdConfig.from_preset("balanced"),
                lookahead=120,
                report_name="verification_report.json",
                accept_covered=False,
                reorder_recovery=False,
            )

            self.assertEqual(report["status"], "fail")
            self.assertEqual(report["summary"]["matched_exact"], 1)
            self.assertEqual(report["summary"]["matched_covered"], 0)
            self.assertEqual(report["summary"]["missing"], 1)
            self.assertEqual(report["matches"][0]["result"], "matched")
            self.assertEqual(
                report["matches"][0]["best_same_type_candidate"]["global_index"], 2
            )

    def test_normalization_strips_labels_citations_comments_and_refs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paper_id = "9999.00010"
            data_dir, llm_output_dir = self._paper_paths(root, "1-100", paper_id)
            statements_path = self._write_statements(
                data_dir,
                paper_id,
                [
                    {
                        "type": "definition",
                        "label": None,
                        "statement": (
                            "Definition 7 (Rotation Sequence). "
                            "For a pair $(\\alpha,\\beta)$ \\cite{ABC12} % noisy comment\n"
                            "the sequence is defined as in \\eqref{eq:rot}."
                        ),
                        "line_number": 4,
                    }
                ],
            )
            self._write_llm_part(
                llm_output_dir,
                paper_id,
                1,
                [
                    {
                        "type": "definition",
                        "statement": "For a pair (alpha,beta) the sequence is defined as in equation rot.",
                    }
                ],
            )

            report = verify_paper(
                paper_id=paper_id,
                statements_path=statements_path,
                processed_dir=root / "processed_output",
                cfg=ThresholdConfig.from_preset("balanced"),
                lookahead=120,
                report_name="verification_report.json",
            )
            self.assertEqual(report["status"], "pass")
            self.assertEqual(report["summary"]["matched_exact"], 1)
            self.assertEqual(report["summary"]["matched_covered"], 0)

    def test_normalization_handles_font_macros_and_dropped_refs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paper_id = "9999.00016"
            data_dir, llm_output_dir = self._paper_paths(root, "1-100", paper_id)
            statements_path = self._write_statements(
                data_dir,
                paper_id,
                [
                    {
                        "type": "theorem",
                        "label": None,
                        "statement": (
                            "\\thlabel{th:fmt} For each $x\\in\\mathcal{X}$, let "
                            "$\\bm{v}=\\mathbf{y}$ in \\emph{normal form}; see \\Cref{sec:one}."
                        ),
                        "line_number": 8,
                    }
                ],
            )
            self._write_llm_part(
                llm_output_dir,
                paper_id,
                1,
                [
                    {
                        "type": "theorem",
                        "statement": "For each x in X, let v = y in normal form.",
                    }
                ],
            )

            report = verify_paper(
                paper_id=paper_id,
                statements_path=statements_path,
                processed_dir=root / "processed_output",
                cfg=ThresholdConfig.from_preset("balanced"),
                lookahead=120,
                report_name="verification_report.json",
            )
            self.assertEqual(report["status"], "pass")
            self.assertEqual(report["summary"]["matched_exact"], 1)

    def test_gold_references_non_list_raises_parseability_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paper_id = "9999.00010a"
            data_dir, _llm_output_dir = self._paper_paths(root, "1-100", paper_id)
            statements_path = self._write_statements(
                data_dir,
                paper_id,
                [
                    {
                        "type": "definition",
                        "statement": "alpha beta gamma",
                        "references": {"raw": "Lemma 1"},
                    }
                ],
            )

            with self.assertRaises(ParseabilityError) as ctx:
                load_gold_paper(statements_path)

            self.assertIn("statements[1].references", ctx.exception.errors[0]["error"])

    def test_gold_top_level_payload_must_be_mapping(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "statements.json"
            path.write_text("[]", encoding="utf-8")

            with self.assertRaises(ParseabilityError) as ctx:
                load_gold_paper(path)

            self.assertIn(
                "top-level payload must be a mapping",
                ctx.exception.errors[0]["error"],
            )

    def test_gold_statements_field_is_required(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "statements.json"
            path.write_text("{}", encoding="utf-8")

            with self.assertRaises(ParseabilityError) as ctx:
                load_gold_paper(path)

            self.assertIn(
                "missing top-level statements field",
                ctx.exception.errors[0]["error"],
            )

    def test_gold_statements_field_must_be_list(self) -> None:
        invalid_payloads = (
            {"statements": None},
            {"statements": {}},
        )
        for payload in invalid_payloads:
            with self.subTest(payload=payload):
                with tempfile.TemporaryDirectory() as tmpdir:
                    path = Path(tmpdir) / "statements.json"
                    path.write_text(json.dumps(payload), encoding="utf-8")

                    with self.assertRaises(ParseabilityError) as ctx:
                        load_gold_paper(path)

                    self.assertIn(
                        "statements must be a list",
                        ctx.exception.errors[0]["error"],
                    )

    def test_gold_explicit_empty_statements_list_is_valid(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "statements.json"
            path.write_text('{"statements": []}', encoding="utf-8")

            gold_paper = load_gold_paper(path)

            self.assertEqual(gold_paper.statements, ())

    def test_gold_references_non_mapping_item_raises_parseability_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paper_id = "9999.00010b"
            data_dir, _llm_output_dir = self._paper_paths(root, "1-100", paper_id)
            statements_path = self._write_statements(
                data_dir,
                paper_id,
                [
                    {
                        "type": "definition",
                        "statement": "alpha beta gamma",
                        "references": ["bad"],
                    }
                ],
            )

            with self.assertRaises(ParseabilityError) as ctx:
                load_gold_paper(statements_path)

            self.assertIn(
                "statements[1].references[0]", ctx.exception.errors[0]["error"]
            )

    def test_gold_ref_objects_non_mapping_item_raises_parseability_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paper_id = "9999.00010c"
            data_dir, _llm_output_dir = self._paper_paths(root, "1-100", paper_id)
            path = data_dir / "statements.json"
            path.write_text(
                json.dumps(
                    {
                        "paper_id": paper_id,
                        "source_files": [f"{paper_id}.tex"],
                        "statements": [
                            {"type": "definition", "statement": "alpha beta gamma"}
                        ],
                        "ref_objects": ["bad"],
                    }
                ),
                encoding="utf-8",
            )

            with self.assertRaises(ParseabilityError) as ctx:
                load_gold_paper(path)

            self.assertIn("ref_objects[0]", ctx.exception.errors[0]["error"])

    def test_gold_ref_objects_non_list_raises_parseability_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paper_id = "9999.00010d"
            data_dir, _llm_output_dir = self._paper_paths(root, "1-100", paper_id)
            path = data_dir / "statements.json"
            path.write_text(
                json.dumps(
                    {
                        "paper_id": paper_id,
                        "source_files": [f"{paper_id}.tex"],
                        "statements": [
                            {"type": "definition", "statement": "alpha beta gamma"}
                        ],
                        "ref_objects": {"index": 0},
                    }
                ),
                encoding="utf-8",
            )

            with self.assertRaises(ParseabilityError) as ctx:
                load_gold_paper(path)

            self.assertIn(
                "ref_objects must be a list", ctx.exception.errors[0]["error"]
            )

    def test_non_list_response_fails_fast_with_parseability_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paper_id = "9999.00011"
            data_dir, llm_output_dir = self._paper_paths(root, "1-100", paper_id)
            statements_path = self._write_statements(
                data_dir,
                paper_id,
                [
                    {
                        "type": "definition",
                        "label": None,
                        "statement": "alpha beta gamma",
                        "line_number": 1,
                    }
                ],
            )
            self._write_llm_part(llm_output_dir, paper_id, 1, "```json\\n[]\\n```")

            with self.assertRaises(ParseabilityError) as ctx:
                verify_paper(
                    paper_id=paper_id,
                    statements_path=statements_path,
                    processed_dir=root / "processed_output",
                    cfg=ThresholdConfig.from_preset("balanced"),
                    lookahead=120,
                    report_name="verification_report.json",
                )
            self.assertIn("response_not_list", str(ctx.exception.errors[0]["error"]))

    def test_earliest_acceptable_in_window_prevents_cursor_cascade(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paper_id = "9999.00012"
            data_dir, llm_output_dir = self._paper_paths(root, "1-100", paper_id)
            statements_path = self._write_statements(
                data_dir,
                paper_id,
                [
                    {
                        "type": "theorem",
                        "label": None,
                        "statement": "Theorem base statement with alpha beta gamma.",
                        "line_number": 1,
                    },
                    {
                        "type": "proposition",
                        "label": None,
                        "statement": "Proposition A exact.",
                        "line_number": 2,
                    },
                    {
                        "type": "proposition",
                        "label": None,
                        "statement": "Proposition B exact.",
                        "line_number": 3,
                    },
                    {
                        "type": "proposition",
                        "label": None,
                        "statement": "Proposition C exact.",
                        "line_number": 4,
                    },
                ],
            )
            self._write_llm_part(
                llm_output_dir,
                paper_id,
                1,
                [
                    {
                        "type": "theorem",
                        "statement": "Theorem base statement with alpha gamma.",
                    },
                    {"type": "proposition", "statement": "Proposition A exact."},
                    {"type": "proposition", "statement": "Proposition B exact."},
                    {"type": "proposition", "statement": "Proposition C exact."},
                ],
            )
            self._write_llm_part(
                llm_output_dir,
                paper_id,
                2,
                [
                    {
                        "type": "theorem",
                        "statement": "Theorem base statement with alpha beta gamma.",
                    }
                ],
            )

            legacy_report = verify_paper(
                paper_id=paper_id,
                statements_path=statements_path,
                processed_dir=root / "processed_output",
                cfg=ThresholdConfig.from_preset("balanced"),
                lookahead=120,
                report_name="verification_report_legacy.json",
                selection="best_composite",
            )
            robust_report = verify_paper(
                paper_id=paper_id,
                statements_path=statements_path,
                processed_dir=root / "processed_output",
                cfg=ThresholdConfig.from_preset("balanced"),
                lookahead=120,
                report_name="verification_report_robust.json",
                selection="earliest_acceptable",
            )

            self.assertEqual(legacy_report["summary"]["missing"], 3)
            self.assertEqual(robust_report["summary"]["missing"], 0)
            self.assertEqual(legacy_report["status"], "fail")
            self.assertEqual(robust_report["status"], "pass")

    def test_second_pass_reorder_recovery_recovers_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paper_id = "9999.00017"
            data_dir, llm_output_dir = self._paper_paths(root, "1-100", paper_id)
            statements_path = self._write_statements(
                data_dir,
                paper_id,
                [
                    {
                        "type": "theorem",
                        "label": None,
                        "statement": "alpha zephyr quokka lattice.",
                        "line_number": 1,
                    },
                    {
                        "type": "theorem",
                        "label": None,
                        "statement": "beta nebula vortex prism.",
                        "line_number": 2,
                    },
                ],
            )
            self._write_llm_part(
                llm_output_dir,
                paper_id,
                1,
                [
                    {"type": "theorem", "statement": "beta nebula vortex prism."},
                    {"type": "theorem", "statement": "filler unrelated anchor phrase."},
                ],
            )
            self._write_llm_part(
                llm_output_dir,
                paper_id,
                2,
                [{"type": "theorem", "statement": "alpha zephyr quokka lattice."}],
            )

            without_recovery = verify_paper(
                paper_id=paper_id,
                statements_path=statements_path,
                processed_dir=root / "processed_output",
                cfg=ThresholdConfig.from_preset("balanced"),
                lookahead=1,
                report_name="verification_report_without_reorder.json",
                reorder_recovery=False,
            )
            with_recovery = verify_paper(
                paper_id=paper_id,
                statements_path=statements_path,
                processed_dir=root / "processed_output",
                cfg=ThresholdConfig.from_preset("balanced"),
                lookahead=1,
                report_name="verification_report_with_reorder.json",
                reorder_recovery=True,
            )

            self.assertEqual(without_recovery["summary"]["missing"], 1)
            self.assertEqual(with_recovery["summary"]["missing"], 0)
            self.assertEqual(without_recovery["status"], "fail")
            self.assertEqual(with_recovery["status"], "pass")
            self.assertTrue(
                any(
                    match["reason"] == "matched_second_pass_reorder"
                    for match in with_recovery["matches"]
                )
            )
            self.assertTrue(with_recovery["config"]["reorder_recovery"])

    def test_reorder_recovery_replaces_entries_without_mutating_originals(
        self,
    ) -> None:
        gold = self._mk_gold(1, "theorem", "alpha beta gamma delta epsilon")
        candidate = self._mk_candidate(0, "theorem", "alpha beta gamma delta epsilon")
        original = MatchResult(
            gold_index=1,
            gold_type="theorem",
            gold_label=None,
            gold_line_number=None,
            gold_excerpt="alpha beta gamma delta epsilon",
            result="missing",
            reason="no_acceptable_same_type_match",
            match_quality="none",
            coverage_metrics=None,
            recovered_out_of_window=False,
            best_same_type_candidate=None,
            best_cross_type_candidate=None,
        )
        results = [original]

        updated = reorder_recovery(
            results,
            [gold],
            [candidate],
            ThresholdConfig.from_preset("balanced"),
            set(),
            {"theorem": [0]},
        )

        self.assertIs(results[0], original)
        self.assertEqual(original.result, "missing")
        self.assertIsNot(updated[0], original)
        self.assertEqual(updated[0].result, "matched")
        self.assertEqual(updated[0].reason, "matched_second_pass_reorder")
        self.assertEqual(updated[0].match_quality, "exact")
        self.assertIsNotNone(updated[0].best_same_type_candidate)

    def test_report_json_includes_report_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paper_id = "9999.00018"
            data_dir, llm_output_dir = self._paper_paths(root, "1-100", paper_id)
            statements_path = self._write_statements(
                data_dir,
                paper_id,
                [
                    {
                        "type": "theorem",
                        "label": None,
                        "statement": "Exact theorem.",
                        "line_number": 1,
                    }
                ],
            )
            self._write_llm_part(
                llm_output_dir,
                paper_id,
                1,
                [{"type": "theorem", "statement": "Exact theorem."}],
            )

            report = verify_paper(
                paper_id=paper_id,
                statements_path=statements_path,
                processed_dir=root / "processed_output",
                cfg=ThresholdConfig.from_preset("balanced"),
                lookahead=120,
                report_name="verification_report.json",
            )

            report_path = Path(report["report_path"])
            self.assertTrue(report_path.exists())
            written = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(written["report_path"], str(report_path))

    def test_normalization_maps_arrow_to_implies_not_ge(self) -> None:
        normalized = normalize_statement_text("If a=>b and c>=d then done.")
        self.assertIn("implies", normalized)
        self.assertIn("ge", normalized)

    def test_skipped_candidate_warnings_are_reported(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paper_id = "9999.00019"
            data_dir, llm_output_dir = self._paper_paths(root, "1-100", paper_id)
            statements_path = self._write_statements(
                data_dir,
                paper_id,
                [
                    {
                        "type": "theorem",
                        "label": None,
                        "statement": "alpha beta",
                        "line_number": 2,
                    }
                ],
            )
            self._write_llm_part(
                llm_output_dir,
                paper_id,
                1,
                [
                    {"type": "theorem", "statement": "alpha beta"},
                    {"type": "theorem"},
                    "not-a-dict",
                    {"statement": "missing type"},
                ],
            )

            report = verify_paper(
                paper_id=paper_id,
                statements_path=statements_path,
                processed_dir=root / "processed_output",
                cfg=ThresholdConfig.from_preset("balanced"),
                lookahead=120,
                report_name="verification_report.json",
            )

            self.assertEqual(report["status"], "pass")
            self.assertEqual(report["summary"]["skipped_candidates"], 3)
            self.assertEqual(len(report["parse_warnings"]), 3)

    def test_candidate_global_index_is_assigned_immutably(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            llm_output_dir = root / "llm_output"
            llm_output_dir.mkdir(parents=True, exist_ok=True)

            payload_1 = {"response": [{"type": "theorem", "statement": "zeta"}]}
            payload_2 = {"response": [{"type": "theorem", "statement": "alpha"}]}
            (llm_output_dir / "paper_part_002.json").write_text(
                json.dumps(payload_1), encoding="utf-8"
            )
            (llm_output_dir / "paper_part_001.json").write_text(
                json.dumps(payload_2), encoding="utf-8"
            )

            candidates, parse_errors, _, parse_warnings = load_candidates(
                [llm_output_dir]
            )
            self.assertEqual(parse_errors, [])
            self.assertEqual(parse_warnings, [])
            self.assertEqual(
                [candidate.global_index for candidate in candidates], [0, 1]
            )
            self.assertEqual(candidates[0].statement_raw, "alpha")
            with self.assertRaises(FrozenInstanceError):
                candidates[0].global_index = 99

    def test_disable_diagnostics_skips_cross_type_candidate_diagnostics(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paper_id = "9999.00020"
            data_dir, llm_output_dir = self._paper_paths(root, "1-100", paper_id)
            statements_path = self._write_statements(
                data_dir,
                paper_id,
                [
                    {
                        "type": "theorem",
                        "label": None,
                        "statement": "alpha beta gamma",
                        "line_number": 1,
                    }
                ],
            )
            self._write_llm_part(
                llm_output_dir,
                paper_id,
                1,
                [{"type": "proposition", "statement": "alpha beta gamma"}],
            )

            report = verify_paper(
                paper_id=paper_id,
                statements_path=statements_path,
                processed_dir=root / "processed_output",
                cfg=ThresholdConfig.from_preset("balanced"),
                lookahead=120,
                report_name="verification_report.json",
                include_diagnostics=False,
            )

            self.assertIsNone(report["matches"][0]["best_cross_type_candidate"])

    def test_exact_match_is_selected_with_many_same_and_cross_type_distractors(
        self,
    ) -> None:
        gold = self._mk_gold(
            1, "theorem", "Theorem base statement with alpha beta gamma."
        )
        candidates = [
            self._mk_candidate(
                0, "theorem", "Theorem base statement with alpha beta gamma."
            ),
        ]
        for idx in range(1, 80):
            if idx % 2 == 0:
                candidates.append(
                    self._mk_candidate(idx, "theorem", f"unrelated theorem {idx}")
                )
            else:
                candidates.append(
                    self._mk_candidate(
                        idx, "proposition", f"cross type statement {idx}"
                    )
                )

        cfg = ThresholdConfig.from_preset("balanced")
        [match] = compare_paper(
            [gold],
            candidates,
            cfg,
            lookahead=120,
            selection="earliest_acceptable",
            reorder_recovery_enabled=False,
            include_diagnostics=True,
        )

        self.assertEqual(match.result, "matched")
        self.assertEqual(match.reason, "matched_same_type")
        self.assertIsNotNone(match.best_same_type_candidate)
        self.assertEqual(match.best_same_type_candidate.global_index, 0)
        self.assertEqual(match.best_same_type_candidate.metrics["composite"], 100.0)
        self.assertIsNotNone(match.best_cross_type_candidate)

    def test_cli_requires_processed_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            data_dir = root / "data"
            data_dir.mkdir(parents=True, exist_ok=True)
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "doc_processing.research_pipeline.s06_analysis.run_verify_gold_set",
                    "--all",
                    "--data-dir",
                    str(data_dir),
                ],
                cwd=Path(__file__).resolve().parents[4],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("--processed-dir", result.stderr)

    def test_cli_missing_paper_id_statements_returns_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            data_dir = root / "data"
            processed_dir = root / "processed_output"
            data_dir.mkdir(parents=True, exist_ok=True)
            processed_dir.mkdir(parents=True, exist_ok=True)

            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "doc_processing.research_pipeline.s06_analysis.run_verify_gold_set",
                    "--paper-id",
                    "9999.40404",
                    "--data-dir",
                    str(data_dir),
                    "--processed-dir",
                    str(processed_dir),
                ],
                cwd=Path(__file__).resolve().parents[4],
                capture_output=True,
                text=True,
            )

            self.assertEqual(result.returncode, 1)
            self.assertIn(
                "Error: statements.json not found for paper 9999.40404",
                result.stdout,
            )

    def test_compare_paper_exact_match_is_stable_with_hopeless_long_candidates(
        self,
    ) -> None:
        gold = self._mk_gold(1, "definition", "alpha beta gamma delta epsilon")
        exact = self._mk_candidate(0, "definition", "alpha beta gamma delta epsilon")
        unrelated_text = " ".join(f"token{i}" for i in range(1500))
        long_candidates = [
            self._mk_candidate(i + 1, "definition", unrelated_text) for i in range(12)
        ]
        candidates = [exact, *long_candidates]

        [match] = compare_paper(
            [gold],
            candidates,
            ThresholdConfig.from_preset("balanced"),
            lookahead=120,
            selection="earliest_acceptable",
            reorder_recovery_enabled=False,
            include_diagnostics=True,
        )

        self.assertEqual(match.result, "matched")
        self.assertIsNotNone(match.best_same_type_candidate)
        self.assertEqual(match.best_same_type_candidate.global_index, 0)
        self.assertEqual(match.best_same_type_candidate.metrics["composite"], 100.0)

    def test_compare_paper_handles_duplicate_candidates_wrong_type_and_long_partial(
        self,
    ) -> None:
        cfg = ThresholdConfig.from_preset("balanced")
        gold = self._mk_gold(1, "theorem", "alpha beta gamma delta epsilon")

        [duplicate_match] = compare_paper(
            [gold],
            [
                self._mk_candidate(0, "theorem", "alpha beta gamma delta epsilon"),
                self._mk_candidate(1, "theorem", "alpha beta gamma delta epsilon"),
            ],
            cfg,
            lookahead=120,
            reorder_recovery_enabled=False,
            include_diagnostics=True,
        )
        self.assertEqual(duplicate_match.result, "matched")
        self.assertIsNotNone(duplicate_match.best_same_type_candidate)
        self.assertEqual(duplicate_match.best_same_type_candidate.global_index, 0)

        [wrong_type_match] = compare_paper(
            [gold],
            [self._mk_candidate(0, "proposition", "alpha beta gamma delta epsilon")],
            cfg,
            lookahead=120,
            reorder_recovery_enabled=False,
            include_diagnostics=True,
        )
        self.assertEqual(wrong_type_match.result, "type_mismatch")
        self.assertIsNone(wrong_type_match.best_same_type_candidate)
        self.assertIsNotNone(wrong_type_match.best_cross_type_candidate)

        long_partial = "alpha beta " + " ".join(f"noise{i}" for i in range(200))
        [long_match] = compare_paper(
            [gold],
            [self._mk_candidate(0, "theorem", long_partial)],
            cfg,
            lookahead=120,
            reorder_recovery_enabled=False,
            include_diagnostics=True,
        )
        self.assertEqual(long_match.result, "missing")
        self.assertIsNotNone(long_match.best_same_type_candidate)
        self.assertLess(long_match.best_same_type_candidate.metrics["composite"], 78.0)


if __name__ == "__main__":
    unittest.main()
