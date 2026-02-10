import json
import subprocess
import sys
import tempfile
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path
from unittest.mock import patch

from verify_gold_set import ParseabilityError, ThresholdConfig, verify_paper
from verify_gold_set.io import load_candidates
from verify_gold_set.match import compare_paper
from verify_gold_set.normalize import normalize_statement_text
from verify_gold_set.scoring import is_covered_match, is_full_match, score_candidate
from verify_gold_set.types import Candidate, GoldStatement, tokenize_norm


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
                cfg=ThresholdConfig.from_preset("balanced"),
                lookahead=120,
                report_name="verification_report.json",
            )
            self.assertEqual(report["status"], "pass")
            self.assertEqual(report["summary"]["matched_full"], 1)

    def test_gold_statement_field_is_preferred_over_legacy_content(self) -> None:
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
                        "content": (
                            "Lemma statement text. "
                            "\\begin{proof}This proof text should not be part of matching.\\end{proof}"
                        ),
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
                cfg=ThresholdConfig.from_preset("balanced"),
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
                data_dir, paper_id, [{"type": "theorem", "label": None, "content": text, "line_number": 1}]
            )
            self._write_llm_part(llm_output_dir, paper_id, 1, [{"type": "proposition", "statement": text}])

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
                cfg=ThresholdConfig.from_preset("balanced"),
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
                    cfg=ThresholdConfig.from_preset("balanced"),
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

    def test_gold_deduping_ignores_exact_duplicate_entries(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paper_id = "9999.00021"
            data_dir, llm_output_dir = self._paper_paths(root, "1-100", paper_id)
            statements_path = self._write_statements(
                data_dir,
                paper_id,
                [
                    {"type": "theorem", "label": "T1", "content": "Duplicate theorem statement.", "line_number": 2},
                    {"type": "theorem", "label": "T2", "content": "Duplicate theorem statement.", "line_number": 3},
                ],
            )
            self._write_llm_part(
                llm_output_dir,
                paper_id,
                1,
                [{"type": "theorem", "statement": "Duplicate theorem statement."}],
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
            self.assertEqual(report["summary"]["gold_total"], 1)
            self.assertEqual(report["summary"]["gold_duplicates_ignored"], 1)
            self.assertEqual(report["config"]["dedupe_gold"], True)
            self.assertEqual(report["config"]["gold_duplicate_groups"], [[1, 2]])

    def test_gold_deduping_can_be_disabled_if_needed(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paper_id = "9999.00022"
            data_dir, llm_output_dir = self._paper_paths(root, "1-100", paper_id)
            statements_path = self._write_statements(
                data_dir,
                paper_id,
                [
                    {"type": "theorem", "label": "T1", "content": "Duplicate theorem statement.", "line_number": 2},
                    {"type": "theorem", "label": "T2", "content": "Duplicate theorem statement.", "line_number": 3},
                ],
            )
            self._write_llm_part(
                llm_output_dir,
                paper_id,
                1,
                [{"type": "theorem", "statement": "Duplicate theorem statement."}],
            )

            report = verify_paper(
                paper_id=paper_id,
                statements_path=statements_path,
                processed_dir=root / "processed_output",
                cfg=ThresholdConfig.from_preset("balanced"),
                lookahead=120,
                report_name="verification_report.json",
                dedupe_gold=False,
            )

            self.assertEqual(report["status"], "fail")
            self.assertEqual(report["summary"]["gold_total"], 2)
            self.assertEqual(report["summary"]["gold_duplicates_ignored"], 0)
            self.assertEqual(report["summary"]["missing"], 1)
            self.assertEqual(report["config"]["dedupe_gold"], False)
            self.assertEqual(report["config"]["gold_duplicate_groups"], [])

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
                        "content": "alpha beta gamma delta epsilon zeta eta theta",
                        "line_number": 1,
                    },
                    {"type": "theorem", "label": "T2", "content": "omega psi chi phi", "line_number": 2},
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
                    {"type": "theorem", "statement": "alpha beta gamma delta epsilon zeta eta theta"},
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
            self.assertEqual(report["matches"][0]["best_same_type_candidate"]["global_index"], 0)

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
                        "content": "alpha beta gamma delta epsilon zeta eta theta",
                        "line_number": 1,
                    },
                    {"type": "theorem", "label": "T2", "content": "omega psi chi phi", "line_number": 2},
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
                    {"type": "theorem", "statement": "alpha beta gamma delta epsilon zeta eta theta"},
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
            self.assertEqual(report["matches"][0]["best_same_type_candidate"]["global_index"], 2)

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
                cfg=ThresholdConfig.from_preset("balanced"),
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
                any(match["reason"] == "matched_second_pass_reorder" for match in with_recovery["matches"])
            )
            self.assertTrue(with_recovery["config"]["reorder_recovery"])

    def test_report_json_includes_report_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paper_id = "9999.00018"
            data_dir, llm_output_dir = self._paper_paths(root, "1-100", paper_id)
            statements_path = self._write_statements(
                data_dir,
                paper_id,
                [{"type": "theorem", "label": None, "content": "Exact theorem.", "line_number": 1}],
            )
            self._write_llm_part(llm_output_dir, paper_id, 1, [{"type": "theorem", "statement": "Exact theorem."}])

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
                [{"type": "theorem", "label": None, "content": "alpha beta", "line_number": 2}],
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
            (llm_output_dir / "paper_part_002.json").write_text(json.dumps(payload_1), encoding="utf-8")
            (llm_output_dir / "paper_part_001.json").write_text(json.dumps(payload_2), encoding="utf-8")

            candidates, parse_errors, _, parse_warnings = load_candidates([llm_output_dir])
            self.assertEqual(parse_errors, [])
            self.assertEqual(parse_warnings, [])
            self.assertEqual([candidate.global_index for candidate in candidates], [0, 1])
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
                [{"type": "theorem", "label": None, "content": "alpha beta gamma", "line_number": 1}],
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

    def test_scoring_call_count_is_lower_than_legacy_scan(self) -> None:
        gold = self._mk_gold(1, "theorem", "Theorem base statement with alpha beta gamma.")
        candidates = [
            self._mk_candidate(0, "theorem", "Theorem base statement with alpha beta gamma."),
        ]
        for idx in range(1, 80):
            if idx % 2 == 0:
                candidates.append(self._mk_candidate(idx, "theorem", f"unrelated theorem {idx}"))
            else:
                candidates.append(self._mk_candidate(idx, "proposition", f"cross type statement {idx}"))

        cfg = ThresholdConfig.from_preset("balanced")
        lookahead = 120
        selection = "earliest_acceptable"
        cursor = 0
        total = len(candidates)
        window_end = min(total, cursor + max(1, lookahead))

        legacy_calls = 0

        def legacy_select(indices: range, same_type: bool, mode: str) -> tuple[object, object, object]:
            nonlocal legacy_calls
            best_any = None
            best_strict = None
            best_covered = None

            for idx in indices:
                candidate = candidates[idx]
                if same_type and candidate.statement_type != gold.statement_type:
                    continue
                if (not same_type) and candidate.statement_type == gold.statement_type:
                    continue

                legacy_calls += 1
                scores = score_candidate(gold, candidate)
                scored = (idx, scores)

                if best_any is None or scores.composite > best_any[1].composite:
                    best_any = scored

                if is_full_match(scores, cfg):
                    if mode == "earliest":
                        return best_any, scored, best_covered
                    if best_strict is None or scores.composite > best_strict[1].composite:
                        best_strict = scored

                if is_covered_match(scores, cfg):
                    if best_covered is None or (mode == "best" and scores.composite > best_covered[1].composite):
                        best_covered = scored

            return best_any, best_strict, best_covered

        mode = "earliest" if selection == "earliest_acceptable" else "best"
        _, strict_window, covered_window = legacy_select(range(cursor, window_end), True, mode)
        matched = strict_window or covered_window
        if matched is None:
            legacy_select(range(window_end, total), True, "best")
        legacy_select(range(cursor, total), True, "best")
        legacy_select(range(cursor, total), False, "best")

        new_calls = 0
        original_score_candidate = score_candidate

        def counted_score_candidate(gold_stmt: GoldStatement, cand: Candidate):
            nonlocal new_calls
            new_calls += 1
            return original_score_candidate(gold_stmt, cand)

        with patch("verify_gold_set.match.score_candidate", side_effect=counted_score_candidate):
            compare_paper(
                [gold],
                candidates,
                cfg,
                lookahead=lookahead,
                selection=selection,
                reorder_recovery_enabled=False,
                include_diagnostics=True,
            )

        self.assertLess(new_calls, legacy_calls)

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
