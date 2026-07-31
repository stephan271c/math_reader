import tempfile
from pathlib import Path

from doc_processing.research_pipeline.s06_analysis.statement_verifier.engine import (
    verify_paper,
)
from doc_processing.research_pipeline.s06_analysis.statement_verifier.types import (
    ThresholdConfig,
)
from doc_processing.research_pipeline.s06_analysis.statement_verifier.match import (
    compare_paper,
)
from doc_processing.research_pipeline.s06_analysis.statement_verifier.recovery import (
    reorder_recovery,
)
from doc_processing.matching.scoring import (
    CompositeWeights,
)
from doc_processing.research_pipeline.s06_analysis.statement_verifier.types import (
    MatchResult,
)

from ._verify_gold_set_support import VerifyGoldSetTestCase


class MatchingTests(VerifyGoldSetTestCase):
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
                mode="historical",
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
            reorder_recovery=False,
            accept_covered=False,
            include_diagnostics=True,
        )
        weighted_matches = compare_paper(
            [gold],
            [candidate],
            cfg,
            lookahead=120,
            selection="earliest_acceptable",
            reorder_recovery=False,
            accept_covered=False,
            include_diagnostics=True,
            composite_weights=CompositeWeights(0.60, 0.20, 0.20),
        )

        self.assertEqual(default_matches[0].result, "missing")
        self.assertEqual(weighted_matches[0].result, "matched")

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
                mode="historical",
                report_name="verification_report.json",
                collect_diagnostics=True,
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
                mode="historical",
                report_name="verification_report.json",
            )
            self.assertEqual(report["status"], "pass")
            self.assertTrue(report["matches"][0]["recovered_out_of_window"])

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
                mode="historical",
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
                mode="historical",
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
                mode="historical",
                report_name="verification_report_legacy.json",
                selection="best_composite",
            )
            robust_report = verify_paper(
                paper_id=paper_id,
                statements_path=statements_path,
                processed_dir=root / "processed_output",
                cfg=ThresholdConfig.from_preset("balanced"),
                lookahead=120,
                mode="historical",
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
                mode="historical",
                report_name="verification_report_without_reorder.json",
                reorder_recovery=False,
            )
            with_recovery = verify_paper(
                paper_id=paper_id,
                statements_path=statements_path,
                processed_dir=root / "processed_output",
                cfg=ThresholdConfig.from_preset("balanced"),
                lookahead=1,
                mode="historical",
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
            reorder_recovery=False,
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
            reorder_recovery=False,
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
            reorder_recovery=False,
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
            reorder_recovery=False,
            include_diagnostics=True,
        )
        self.assertEqual(long_match.result, "missing")
        self.assertIsNotNone(long_match.best_same_type_candidate)
        self.assertLess(long_match.best_same_type_candidate.metrics["composite"], 78.0)
