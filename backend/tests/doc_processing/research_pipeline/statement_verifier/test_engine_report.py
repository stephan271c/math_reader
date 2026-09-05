import json
import tempfile
from pathlib import Path

from doc_processing.research_pipeline.s06_analysis.statement_verifier.engine import (
    verify_paper,
)
from doc_processing.research_pipeline.s06_analysis.statement_verifier.types import (
    ParseabilityError,
    ThresholdConfig,
)
from doc_processing.research_pipeline.s06_analysis.statement_verifier.match import (
    compare_paper,
)
from doc_processing.research_pipeline.s06_analysis.statement_verifier.policy_eval import (
    LoadedPaper,
    Profile,
    evaluate_profile,
)
from doc_processing.research_pipeline.s06_analysis.statement_verifier.report import (
    compute_verification_statuses,
    summarize_matches,
)
from doc_processing.research_pipeline.s06_analysis.statement_verifier.v1 import (
    EVIDENCE_V1_REPORT_NAME,
    EVIDENCE_V1_SCHEMA_VERSION,
    PRODUCTION_BASELINE_POLICY_ID,
)

from ._verify_gold_set_support import VerifyGoldSetTestCase


class EngineReportTests(VerifyGoldSetTestCase):
    def test_modern_mode_rejects_legacy_tuning(self) -> None:
        with self.assertRaisesRegex(ValueError, "require mode='historical'"):
            verify_paper(
                paper_id="not-loaded",
                statements_path=Path("unused-statements.json"),
                processed_dir=Path("unused-processed"),
                cfg=ThresholdConfig.from_preset("lenient"),
                lookahead=120,
                report_name=None,
                strictness="lenient",
            )

    def test_default_mode_writes_modern_report_without_overwriting_historical(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paper_id = "9999.00000"
            data_dir, llm_output_dir = self._paper_paths(root, "1-100", paper_id)
            statements_path = self._write_statements(
                data_dir,
                paper_id,
                [
                    {
                        "type": "theorem",
                        "label": None,
                        "statement": "An exact modern theorem.",
                        "line_number": 1,
                    }
                ],
            )
            self._write_llm_part(
                llm_output_dir,
                paper_id,
                1,
                [{"type": "theorem", "statement": "An exact modern theorem."}],
            )
            historical_path = llm_output_dir / "verification_report.json"
            historical_bytes = b'{"historical": true}\n'
            historical_path.write_bytes(historical_bytes)

            report = verify_paper(
                paper_id=paper_id,
                statements_path=statements_path,
                processed_dir=root / "processed_output",
                cfg=ThresholdConfig.from_preset("balanced"),
                lookahead=120,
                report_name=None,
            )

            self.assertEqual(report["schema_version"], EVIDENCE_V1_SCHEMA_VERSION)
            self.assertEqual(report["policy_id"], PRODUCTION_BASELINE_POLICY_ID)
            self.assertEqual(
                report["report_path"], str(llm_output_dir / EVIDENCE_V1_REPORT_NAME)
            )
            self.assertEqual(report["config"]["mode"], "modern")
            self.assertFalse(report["config"]["collect_diagnostics"])
            self.assertEqual(historical_path.read_bytes(), historical_bytes)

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
                mode="historical",
                report_name="verification_report.json",
            )
            self.assertEqual(report["status"], "pass")
            self.assertEqual(report["summary"]["matched_full"], 1)
            self.assertEqual(report["config"]["mode"], "historical")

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
                mode="historical",
                report_name="verification_report.json",
            )
            self.assertEqual(report["status"], "fail")
            self.assertEqual(report["summary"]["missing"], 1)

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
                mode="historical",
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
                mode="historical",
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
                    mode="historical",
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
                    mode="historical",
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
                    mode="historical",
                    report_name="verification_report.json",
                )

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
                mode="historical",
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
                mode="historical",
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
                mode="historical",
                report_name="verification_report.json",
                accept_covered=False,
            )

            self.assertEqual(report["status"], "fail")
            self.assertEqual(report["status_strict"], "fail")
            self.assertEqual(report["status_coverage"], "pass")
            self.assertEqual(report["summary"]["matched_covered"], 1)
            self.assertFalse(report["config"]["accept_covered"])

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
                mode="historical",
                report_name="verification_report.json",
            )

            report_path = Path(report["report_path"])
            self.assertTrue(report_path.exists())
            written = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(written["report_path"], str(report_path))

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
                mode="historical",
                report_name="verification_report.json",
                collect_diagnostics=False,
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
            reorder_recovery=False,
            include_diagnostics=True,
        )

        self.assertEqual(match.result, "matched")
        self.assertEqual(match.reason, "matched_same_type")
        self.assertIsNotNone(match.best_same_type_candidate)
        self.assertEqual(match.best_same_type_candidate.global_index, 0)
        self.assertEqual(match.best_same_type_candidate.metrics["composite"], 100.0)
        self.assertIsNotNone(match.best_cross_type_candidate)
