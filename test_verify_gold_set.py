import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from verify_gold_set import ParseabilityError, get_threshold_config, verify_paper


class VerifyGoldSetTests(unittest.TestCase):
    def _paper_paths(self, root: Path, bucket: str, paper_id: str) -> tuple[Path, Path]:
        data_paper_dir = root / "data" / bucket / paper_id
        llm_output_dir = (
            root
            / "processed_output"
            / bucket
            / paper_id
            / paper_id
            / paper_id
            / "llm_output"
        )
        data_paper_dir.mkdir(parents=True, exist_ok=True)
        llm_output_dir.mkdir(parents=True, exist_ok=True)
        return data_paper_dir, llm_output_dir

    def _write_statements(self, data_paper_dir: Path, paper_id: str, statements: list[dict]) -> Path:
        path = data_paper_dir / "statements.json"
        payload = {"paper_id": paper_id, "source_files": [f"{paper_id}.tex"], "statements": statements}
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    def _write_llm_part(self, llm_output_dir: Path, paper_id: str, part_num: int, response: object) -> None:
        path = llm_output_dir / f"{paper_id}_part_{part_num:03d}.json"
        payload = {"source_file": "dummy.md", "model": "dummy", "reasoning": [], "response": response}
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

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
                        "content": (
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
                cfg=get_threshold_config("balanced", None, None, None, None),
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
                [{"type": "theorem", "label": None, "content": long_stmt, "line_number": 3}],
            )
            self._write_llm_part(
                llm_output_dir,
                paper_id,
                1,
                [{"type": "theorem", "statement": "For n we have alpha beta gamma delta epsilon zeta eta."}],
            )

            report = verify_paper(
                paper_id=paper_id,
                statements_path=statements_path,
                processed_dir=root / "processed_output",
                cfg=get_threshold_config("balanced", None, None, None, None),
                lookahead=120,
                report_name="verification_report.json",
            )
            self.assertEqual(report["status"], "fail")
            self.assertEqual(report["summary"]["truncated_like"], 1)

    def test_missing_statement_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paper_id = "9999.00003"
            data_dir, llm_output_dir = self._paper_paths(root, "1-100", paper_id)
            statements_path = self._write_statements(
                data_dir,
                paper_id,
                [{"type": "theorem", "label": None, "content": "A full theorem statement.", "line_number": 5}],
            )
            self._write_llm_part(llm_output_dir, paper_id, 1, [])

            report = verify_paper(
                paper_id=paper_id,
                statements_path=statements_path,
                processed_dir=root / "processed_output",
                cfg=get_threshold_config("balanced", None, None, None, None),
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
                data_dir, paper_id, [{"type": "theorem", "label": None, "content": text, "line_number": 1}]
            )
            self._write_llm_part(llm_output_dir, paper_id, 1, [{"type": "proposition", "statement": text}])

            report = verify_paper(
                paper_id=paper_id,
                statements_path=statements_path,
                processed_dir=root / "processed_output",
                cfg=get_threshold_config("balanced", None, None, None, None),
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
                        "content": "This theorem appears in the later part file.",
                        "line_number": 10,
                    }
                ],
            )
            self._write_llm_part(
                llm_output_dir,
                paper_id,
                1,
                [{"type": "theorem", "statement": "Unrelated theorem text in part one."}],
            )
            self._write_llm_part(
                llm_output_dir,
                paper_id,
                2,
                [{"type": "theorem", "statement": "This theorem appears in the later part file."}],
            )

            report = verify_paper(
                paper_id=paper_id,
                statements_path=statements_path,
                processed_dir=root / "processed_output",
                cfg=get_threshold_config("balanced", None, None, None, None),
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
                cfg=get_threshold_config("balanced", None, None, None, None),
                lookahead=120,
                report_name="verification_report.json",
            )
            self.assertEqual(report["status"], "pass")
            self.assertEqual(report["summary"]["gold_total"], 0)
            self.assertEqual(report["summary"]["output_total"], 0)

    def test_no_output_files_and_nonempty_gold_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paper_id = "9999.00007"
            data_dir = root / "data" / "1-100" / paper_id
            data_dir.mkdir(parents=True, exist_ok=True)
            statements_path = self._write_statements(
                data_dir,
                paper_id,
                [{"type": "theorem", "label": None, "content": "Needed theorem statement.", "line_number": 8}],
            )
            # No llm_output files created.

            report = verify_paper(
                paper_id=paper_id,
                statements_path=statements_path,
                processed_dir=root / "processed_output",
                cfg=get_threshold_config("balanced", None, None, None, None),
                lookahead=120,
                report_name="verification_report.json",
            )
            self.assertEqual(report["status"], "fail")
            self.assertEqual(report["summary"]["missing"], 1)

    def test_processed_dir_accepts_bucket_or_root_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paper_id = "9999.00013"
            data_dir, llm_output_dir = self._paper_paths(root, "1-100", paper_id)
            statements_path = self._write_statements(
                data_dir,
                paper_id,
                [{"type": "theorem", "label": None, "content": "Exact theorem statement.", "line_number": 9}],
            )
            self._write_llm_part(
                llm_output_dir,
                paper_id,
                1,
                [{"type": "theorem", "statement": "Exact theorem statement."}],
            )

            for processed_dir in (root / "processed_output", root / "processed_output" / "1-100"):
                report = verify_paper(
                    paper_id=paper_id,
                    statements_path=statements_path,
                    processed_dir=processed_dir,
                    cfg=get_threshold_config("balanced", None, None, None, None),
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
                data_dir, paper_id, [{"type": "theorem", "label": None, "content": text, "line_number": 4}]
            )
            bad_file = llm_output_dir / f"{paper_id}_part_001.json"
            bad_file.write_text("{invalid json", encoding="utf-8")
            self._write_llm_part(llm_output_dir, paper_id, 2, [{"type": "theorem", "statement": text}])

            with self.assertRaises(ParseabilityError):
                verify_paper(
                    paper_id=paper_id,
                    statements_path=statements_path,
                    processed_dir=root / "processed_output",
                    cfg=get_threshold_config("balanced", None, None, None, None),
                    lookahead=120,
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
                        "content": "alpha beta gamma delta epsilon zeta eta theta",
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
                cfg=get_threshold_config("balanced", None, None, None, None),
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
            self.assertEqual(report["matches"][0]["coverage_metrics"]["accepted_by"], "coverage_tier")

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
                        "content": "alpha beta gamma delta epsilon zeta eta theta",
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
                cfg=get_threshold_config("lenient", None, None, None, None),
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
                        "content": "alpha beta gamma delta epsilon zeta eta theta",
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
                cfg=get_threshold_config("lenient", None, None, None, None),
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
                        "content": (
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
                cfg=get_threshold_config("balanced", None, None, None, None),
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
                        "content": (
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
                cfg=get_threshold_config("balanced", None, None, None, None),
                lookahead=120,
                report_name="verification_report.json",
            )
            self.assertEqual(report["status"], "pass")
            self.assertEqual(report["summary"]["matched_exact"], 1)

    def test_non_list_response_fails_fast_with_parseability_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paper_id = "9999.00011"
            data_dir, llm_output_dir = self._paper_paths(root, "1-100", paper_id)
            statements_path = self._write_statements(
                data_dir,
                paper_id,
                [{"type": "definition", "label": None, "content": "alpha beta gamma", "line_number": 1}],
            )
            self._write_llm_part(llm_output_dir, paper_id, 1, "```json\\n[]\\n```")

            with self.assertRaises(ParseabilityError) as ctx:
                verify_paper(
                    paper_id=paper_id,
                    statements_path=statements_path,
                    processed_dir=root / "processed_output",
                    cfg=get_threshold_config("balanced", None, None, None, None),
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
                        "content": "Theorem base statement with alpha beta gamma.",
                        "line_number": 1,
                    },
                    {"type": "proposition", "label": None, "content": "Proposition A exact.", "line_number": 2},
                    {"type": "proposition", "label": None, "content": "Proposition B exact.", "line_number": 3},
                    {"type": "proposition", "label": None, "content": "Proposition C exact.", "line_number": 4},
                ],
            )
            self._write_llm_part(
                llm_output_dir,
                paper_id,
                1,
                [
                    {"type": "theorem", "statement": "Theorem base statement with alpha gamma."},
                    {"type": "proposition", "statement": "Proposition A exact."},
                    {"type": "proposition", "statement": "Proposition B exact."},
                    {"type": "proposition", "statement": "Proposition C exact."},
                ],
            )
            self._write_llm_part(
                llm_output_dir,
                paper_id,
                2,
                [{"type": "theorem", "statement": "Theorem base statement with alpha beta gamma."}],
            )

            legacy_report = verify_paper(
                paper_id=paper_id,
                statements_path=statements_path,
                processed_dir=root / "processed_output",
                cfg=get_threshold_config("balanced", None, None, None, None),
                lookahead=120,
                report_name="verification_report_legacy.json",
                in_window_selection="best_composite",
            )
            robust_report = verify_paper(
                paper_id=paper_id,
                statements_path=statements_path,
                processed_dir=root / "processed_output",
                cfg=get_threshold_config("balanced", None, None, None, None),
                lookahead=120,
                report_name="verification_report_robust.json",
                in_window_selection="earliest_acceptable",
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
                    {"type": "theorem", "label": None, "content": "alpha zephyr quokka lattice.", "line_number": 1},
                    {"type": "theorem", "label": None, "content": "beta nebula vortex prism.", "line_number": 2},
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
                cfg=get_threshold_config("balanced", None, None, None, None),
                lookahead=1,
                report_name="verification_report_without_reorder.json",
                reorder_recovery=False,
            )
            with_recovery = verify_paper(
                paper_id=paper_id,
                statements_path=statements_path,
                processed_dir=root / "processed_output",
                cfg=get_threshold_config("balanced", None, None, None, None),
                lookahead=1,
                report_name="verification_report_with_reorder.json",
                reorder_recovery=True,
            )

            self.assertEqual(without_recovery["summary"]["missing"], 1)
            self.assertEqual(with_recovery["summary"]["missing"], 0)
            self.assertEqual(without_recovery["status"], "fail")
            self.assertEqual(with_recovery["status"], "pass")
            self.assertTrue(
                any(match["reason"] == "matched_second_pass_reorder" for match in with_recovery["matches"])
            )
            self.assertTrue(with_recovery["config"]["reorder_recovery"])

    def test_cli_requires_processed_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            data_dir = root / "data"
            data_dir.mkdir(parents=True, exist_ok=True)
            script = Path(__file__).resolve().parent / "verify_gold_set.py"
            result = subprocess.run(
                [sys.executable, str(script), "--all", "--data-dir", str(data_dir)],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("--processed-dir", result.stderr)


if __name__ == "__main__":
    unittest.main()
