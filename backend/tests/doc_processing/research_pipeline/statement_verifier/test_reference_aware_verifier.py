from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from doc_processing.research_pipeline.s06_analysis.statement_verifier.engine import (
    verify_paper,
)
from doc_processing.research_pipeline.s06_analysis.statement_verifier.reference_analysis import (
    analyze_references,
)
from doc_processing.research_pipeline.s06_analysis.statement_verifier.types import (
    CandidateReport,
    CoverageMetrics,
    GoldPaper,
    GoldStatement,
    MatchResult,
    ThresholdConfig,
)


class ReferenceAwareVerifierTests(unittest.TestCase):
    def _paper_paths(self, root: Path, bucket: str, paper_id: str) -> tuple[Path, Path]:
        data_paper_dir = root / "data" / bucket / paper_id
        model_dir = (
            root / "processed_output" / bucket / paper_id / "llm_output" / "GLM-5"
        )
        data_paper_dir.mkdir(parents=True, exist_ok=True)
        model_dir.mkdir(parents=True, exist_ok=True)
        return data_paper_dir, model_dir

    def _write_statements(
        self,
        data_paper_dir: Path,
        paper_id: str,
        statements: list[dict],
        *,
        ref_objects: list[dict] | None = None,
    ) -> Path:
        path = data_paper_dir / "statements.json"
        payload = {
            "paper_id": paper_id,
            "source_files": [f"{paper_id}.tex"],
            "statements": statements,
            "ref_objects": ref_objects or [],
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    def _write_part(self, model_dir: Path, paper_id: str, response: list[dict]) -> Path:
        part_file = model_dir / f"{paper_id}_part_001.json"
        payload = {
            "source_file": "dummy.md",
            "model": "GLM-5",
            "reasoning": [],
            "response": response,
        }
        part_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return part_file

    def _write_resolved(self, model_dir: Path, statements: list[dict]) -> Path:
        path = model_dir / "resolved_statements.json"
        payload = {"statements": statements, "summary": {}}
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    def _verify(self, *, root: Path, paper_id: str, statements_path: Path) -> dict:
        return verify_paper(
            paper_id=paper_id,
            statements_path=statements_path,
            processed_dir=root / "processed_output",
            cfg=ThresholdConfig.from_preset("balanced"),
            lookahead=120,
            report_name="verification_report.json",
            model="GLM-5",
            reference_analysis=True,
        )

    def _gold_paper(self) -> GoldPaper:
        return GoldPaper(
            statements=(
                GoldStatement(
                    index=1,
                    statement_type="theorem",
                    content_raw="Theorem statement.",
                    content_norm="theorem statement",
                    tokens=frozenset({"theorem", "statement"}),
                    norm_len=len("theorem statement"),
                    label=None,
                    line_number=1,
                    references=(),
                ),
            ),
            ref_objects=(),
        )

    def _candidate_report(self) -> CandidateReport:
        return CandidateReport(
            part_file="9999.10000_part_001.json",
            part_number=1,
            index_in_part=0,
            global_index=0,
            type="theorem",
            excerpt="Theorem statement.",
            metrics={},
        )

    def _coverage_metrics(self) -> CoverageMetrics:
        return CoverageMetrics(
            token_recall=1.0,
            token_precision=1.0,
            accepted_by="coverage_tier",
        )

    def _match(
        self,
        *,
        gold_index: int = 1,
        result: str = "matched",
        candidate: CandidateReport | None = None,
        attach_candidate: bool = True,
    ) -> MatchResult:
        match_quality = "exact" if result == "matched" else "none"
        if result == "covered":
            match_quality = "covered"
        coverage_metrics = self._coverage_metrics() if result == "covered" else None
        best_same_type_candidate = candidate
        if (
            best_same_type_candidate is None
            and attach_candidate
            and result
            in (
                "matched",
                "covered",
            )
        ):
            best_same_type_candidate = self._candidate_report()
        return MatchResult(
            gold_index=gold_index,
            gold_type="theorem",
            gold_label=None,
            gold_line_number=1,
            gold_excerpt="Theorem statement.",
            result=result,  # type: ignore[arg-type]
            reason="test",
            match_quality=match_quality,  # type: ignore[arg-type]
            coverage_metrics=coverage_metrics,
            recovered_out_of_window=False,
            best_same_type_candidate=best_same_type_candidate,
            best_cross_type_candidate=None,
        )

    def test_reference_analysis_rejects_out_of_range_gold_index(self) -> None:
        gold_paper = self._gold_paper()
        for gold_index in (0, 2):
            with self.subTest(gold_index=gold_index):
                with self.assertRaisesRegex(ValueError, "gold_index out of range"):
                    analyze_references(
                        gold_paper=gold_paper,
                        matches=[self._match(gold_index=gold_index, result="missing")],
                        resolved_data=None,
                        unavailable_reason="missing_resolved_report",
                        include_diagnostics=True,
                    )

    def test_match_result_rejects_matched_without_same_type_candidate(
        self,
    ) -> None:
        for result in ("matched", "covered"):
            with self.subTest(result=result):
                with self.assertRaisesRegex(
                    ValueError, "requires best_same_type_candidate"
                ):
                    MatchResult(
                        gold_index=1,
                        gold_type="theorem",
                        gold_label=None,
                        gold_line_number=1,
                        gold_excerpt="Theorem statement.",
                        result=result,  # type: ignore[arg-type]
                        reason="test",
                        match_quality="exact" if result == "matched" else "covered",
                        coverage_metrics=self._coverage_metrics()
                        if result == "covered"
                        else None,
                        recovered_out_of_window=False,
                        best_same_type_candidate=None,
                        best_cross_type_candidate=None,
                    )

    def test_reference_analysis_counts_statement_mention_and_link_separately(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paper_id = "9999.10001"
            data_dir, model_dir = self._paper_paths(root, "1-100", paper_id)
            statements_path = self._write_statements(
                data_dir,
                paper_id,
                [
                    {
                        "type": "lemma",
                        "label": "L1",
                        "statement": "Lemma target statement.",
                        "line_number": 1,
                        "references": [],
                    },
                    {
                        "type": "theorem",
                        "label": "T1",
                        "statement": "Theorem referencing lemma target.",
                        "line_number": 2,
                        "references": [
                            {
                                "raw": "\\ref{lem:L1}",
                                "kind": "absolute",
                                "target": "1",
                                "target_collection": "statements",
                                "target_index": 0,
                            }
                        ],
                    },
                ],
            )
            part_file = self._write_part(
                model_dir,
                paper_id,
                [
                    {"type": "lemma", "statement": "Lemma target statement."},
                    {
                        "type": "theorem",
                        "statement": "Theorem referencing lemma target.",
                    },
                ],
            )
            self._write_resolved(
                model_dir,
                [
                    {
                        "index": 0,
                        "part_file": part_file.name,
                        "part_statement_index": 0,
                        "references": [],
                    },
                    {
                        "index": 1,
                        "part_file": part_file.name,
                        "part_statement_index": 1,
                        "references": [
                            {"raw": "Lemma 1", "kind": "absolute", "resolved_index": 0}
                        ],
                    },
                ],
            )

            report = self._verify(
                root=root, paper_id=paper_id, statements_path=statements_path
            )
            ref_summary = report["reference_analysis"]["summary"]
            self.assertEqual(report["reference_analysis"]["status"], "ok")
            self.assertEqual(ref_summary["gold_total"], 1)
            self.assertEqual(ref_summary["found_total"], 1)
            self.assertEqual(ref_summary["gold_link_total"], 1)
            self.assertEqual(ref_summary["correct_link_total"], 1)
            self.assertEqual(ref_summary["missing_total"], 0)
            self.assertEqual(ref_summary["missing_link_total"], 0)

    def test_reference_analysis_honors_structured_absolute_parse_fields(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paper_id = "9999.10011"
            data_dir, model_dir = self._paper_paths(root, "1-100", paper_id)
            statements_path = self._write_statements(
                data_dir,
                paper_id,
                [
                    {
                        "type": "lemma",
                        "label": "L1",
                        "statement": "Lemma target statement.",
                        "line_number": 1,
                        "references": [],
                    },
                    {
                        "type": "theorem",
                        "label": "T1",
                        "statement": "Theorem referencing lemma target.",
                        "line_number": 2,
                        "references": [
                            {
                                "raw": "\\ref{lem:L1}",
                                "kind": "absolute",
                                "target": "1",
                                "target_collection": "statements",
                                "target_index": 0,
                            }
                        ],
                    },
                ],
            )
            part_file = self._write_part(
                model_dir,
                paper_id,
                [
                    {"type": "lemma", "statement": "Lemma target statement."},
                    {
                        "type": "theorem",
                        "statement": "Theorem referencing lemma target.",
                    },
                ],
            )
            self._write_resolved(
                model_dir,
                [
                    {
                        "index": 0,
                        "part_file": part_file.name,
                        "part_statement_index": 0,
                        "references": [],
                    },
                    {
                        "index": 1,
                        "part_file": part_file.name,
                        "part_statement_index": 1,
                        "references": [
                            {
                                "raw": "Theorem 9.9",
                                "kind": "absolute",
                                "_parsed_type": "Lemma",
                                "_parsed_label": "1",
                                "resolved_index": 0,
                            }
                        ],
                    },
                ],
            )

            report = self._verify(
                root=root, paper_id=paper_id, statements_path=statements_path
            )

            ref_summary = report["reference_analysis"]["summary"]
            self.assertEqual(report["reference_analysis"]["status"], "ok")
            self.assertEqual(ref_summary["found_total"], 1)
            self.assertEqual(ref_summary["missing_total"], 0)
            self.assertEqual(ref_summary["extra_total"], 0)
            self.assertEqual(ref_summary["correct_link_total"], 1)

    def test_reference_analysis_detects_correct_mention_but_wrong_statement_link(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paper_id = "9999.10002"
            data_dir, model_dir = self._paper_paths(root, "1-100", paper_id)
            statements_path = self._write_statements(
                data_dir,
                paper_id,
                [
                    {
                        "type": "lemma",
                        "statement": "Lemma A.",
                        "line_number": 1,
                        "references": [],
                    },
                    {
                        "type": "theorem",
                        "statement": "Theorem with reference.",
                        "line_number": 2,
                        "references": [
                            {
                                "raw": "Lemma A",
                                "kind": "absolute",
                                "target": "1",
                                "target_collection": "statements",
                                "target_index": 0,
                            }
                        ],
                    },
                    {
                        "type": "lemma",
                        "statement": "Lemma B.",
                        "line_number": 3,
                        "references": [],
                    },
                ],
            )
            part_file = self._write_part(
                model_dir,
                paper_id,
                [
                    {"type": "lemma", "statement": "Lemma A."},
                    {"type": "theorem", "statement": "Theorem with reference."},
                    {"type": "lemma", "statement": "Lemma B."},
                ],
            )
            self._write_resolved(
                model_dir,
                [
                    {
                        "index": 0,
                        "part_file": part_file.name,
                        "part_statement_index": 0,
                        "references": [],
                    },
                    {
                        "index": 1,
                        "part_file": part_file.name,
                        "part_statement_index": 1,
                        "references": [
                            {"raw": "Lemma 1", "kind": "absolute", "resolved_index": 2}
                        ],
                    },
                    {
                        "index": 2,
                        "part_file": part_file.name,
                        "part_statement_index": 2,
                        "references": [],
                    },
                ],
            )

            report = self._verify(
                root=root, paper_id=paper_id, statements_path=statements_path
            )
            ref_summary = report["reference_analysis"]["summary"]
            self.assertEqual(ref_summary["found_total"], 1)
            self.assertEqual(ref_summary["missing_total"], 0)
            self.assertEqual(ref_summary["correct_link_total"], 0)
            self.assertEqual(ref_summary["missing_link_total"], 1)
            self.assertEqual(ref_summary["extra_pred_link_total"], 1)

    def test_reference_analysis_handles_semantic_reference_identities(self) -> None:
        cases = [
            (
                "semantic-mention-only",
                "Remark with citation.",
                {
                    "raw": "[AB12]",
                    "kind": "semantic",
                    "target_collection": None,
                    "target_index": None,
                },
                {"raw": "[AB12]", "kind": "semantic"},
                {
                    "gold_total": 1,
                    "found_total": 1,
                    "gold_link_total": 0,
                    "gold_link_unavailable_total": 1,
                    "correct_link_total": 0,
                },
            ),
            (
                "semantic-citation-command-identity",
                "Remark with citation.",
                {
                    "raw": "[haka11]",
                    "kind": "semantic",
                    "target_collection": None,
                    "target_index": None,
                },
                {
                    "raw": r"\cite{haka11}",
                    "kind": "semantic",
                    "citation": r"\cite{haka11}",
                    "citation_items": ["haka11"],
                },
                {
                    "found_total": 1,
                    "missing_total": 0,
                    "gold_link_unavailable_total": 1,
                },
            ),
            (
                "semantic-locator-signature",
                "Remark with citation locator.",
                {
                    "raw": "[AB16, Thm. 1.6]",
                    "kind": "semantic",
                    "target_collection": None,
                    "target_index": None,
                },
                {
                    "raw": "Synthetic Amber-Violet counting theorem [AB16, 1.6]",
                    "kind": "semantic",
                    "citation_items": ["AB16"],
                    "citation_locator": "1.6",
                },
                {"found_total": 1, "missing_total": 0},
            ),
        ]

        for index, (
            case_id,
            statement_text,
            gold_reference,
            predicted_reference,
            expected_summary,
        ) in enumerate(cases):
            with self.subTest(case_id=case_id):
                with tempfile.TemporaryDirectory() as tmpdir:
                    root = Path(tmpdir)
                    paper_id = f"9999.1003{index}"
                    data_dir, model_dir = self._paper_paths(root, "1-100", paper_id)
                    statements_path = self._write_statements(
                        data_dir,
                        paper_id,
                        [
                            {
                                "type": "remark",
                                "statement": statement_text,
                                "line_number": 1,
                                "references": [gold_reference],
                            }
                        ],
                    )
                    part_file = self._write_part(
                        model_dir,
                        paper_id,
                        [{"type": "remark", "statement": statement_text}],
                    )
                    self._write_resolved(
                        model_dir,
                        [
                            {
                                "index": 0,
                                "part_file": part_file.name,
                                "part_statement_index": 0,
                                "references": [predicted_reference],
                            }
                        ],
                    )

                    report = self._verify(
                        root=root,
                        paper_id=paper_id,
                        statements_path=statements_path,
                    )
                    ref_summary = report["reference_analysis"]["summary"]
                    for key, expected in expected_summary.items():
                        self.assertEqual(ref_summary[key], expected)

    def test_reference_analysis_marks_unmatched_source_statement(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paper_id = "9999.10004"
            data_dir, model_dir = self._paper_paths(root, "1-100", paper_id)
            statements_path = self._write_statements(
                data_dir,
                paper_id,
                [
                    {
                        "type": "lemma",
                        "statement": "Target lemma.",
                        "line_number": 1,
                        "references": [],
                    },
                    {
                        "type": "theorem",
                        "statement": "Unmatched theorem statement.",
                        "line_number": 2,
                        "references": [
                            {
                                "raw": "Lemma 1",
                                "kind": "absolute",
                                "target": "1",
                                "target_collection": "statements",
                                "target_index": 0,
                            }
                        ],
                    },
                ],
            )
            part_file = self._write_part(model_dir, paper_id, [])
            self._write_resolved(
                model_dir,
                [
                    {
                        "index": 0,
                        "part_file": part_file.name,
                        "part_statement_index": 0,
                        "references": [],
                    }
                ],
            )

            report = self._verify(
                root=root, paper_id=paper_id, statements_path=statements_path
            )
            theorem_diff = report["matches"][1]["reference_comparison"]
            self.assertEqual(theorem_diff["reason"], "source_statement_unmatched")
            self.assertEqual(theorem_diff["missing_total"], 1)
            self.assertEqual(theorem_diff["missing_link_total"], 1)

    def test_reference_analysis_soft_fails_when_resolved_report_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paper_id = "9999.10005"
            data_dir, model_dir = self._paper_paths(root, "1-100", paper_id)
            statements_path = self._write_statements(
                data_dir,
                paper_id,
                [
                    {
                        "type": "theorem",
                        "statement": "Simple theorem.",
                        "line_number": 1,
                        "references": [],
                    }
                ],
            )
            self._write_part(
                model_dir,
                paper_id,
                [{"type": "theorem", "statement": "Simple theorem."}],
            )

            report = self._verify(
                root=root, paper_id=paper_id, statements_path=statements_path
            )
            self.assertEqual(report["reference_analysis"]["status"], "unavailable")
            self.assertTrue(
                report["reference_analysis"]["reason"].startswith(
                    "missing_resolved_report:"
                )
            )

    def test_reference_analysis_soft_fails_when_resolved_report_is_malformed(
        self,
    ) -> None:
        cases = [
            (
                "invalid-json",
                "{",
                "startswith",
                "invalid_resolved_report_json:",
            ),
            (
                "statements-not-list",
                json.dumps({"statements": "bad"}),
                "equals",
                "invalid_resolved_report_schema:statements_not_list",
            ),
        ]
        for case_id, resolved_text, assertion, expected_reason in cases:
            with self.subTest(case_id=case_id):
                with tempfile.TemporaryDirectory() as tmpdir:
                    root = Path(tmpdir)
                    paper_id = "9999.10015"
                    data_dir, model_dir = self._paper_paths(root, "1-100", paper_id)
                    statements_path = self._write_statements(
                        data_dir,
                        paper_id,
                        [
                            {
                                "type": "theorem",
                                "statement": "Simple theorem.",
                                "line_number": 1,
                                "references": [],
                            }
                        ],
                    )
                    self._write_part(
                        model_dir,
                        paper_id,
                        [{"type": "theorem", "statement": "Simple theorem."}],
                    )
                    (model_dir / "resolved_statements.json").write_text(
                        resolved_text,
                        encoding="utf-8",
                    )

                    report = self._verify(
                        root=root, paper_id=paper_id, statements_path=statements_path
                    )

                    self.assertEqual(
                        report["reference_analysis"]["status"], "unavailable"
                    )
                    reason = report["reference_analysis"]["reason"]
                    if assertion == "startswith":
                        self.assertTrue(reason.startswith(expected_reason))
                    else:
                        self.assertEqual(reason, expected_reason)

    def test_reference_analysis_marks_missing_resolved_statement_tuple(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paper_id = "9999.10006"
            data_dir, model_dir = self._paper_paths(root, "1-100", paper_id)
            statements_path = self._write_statements(
                data_dir,
                paper_id,
                [
                    {
                        "type": "lemma",
                        "statement": "Target lemma.",
                        "line_number": 1,
                        "references": [],
                    },
                    {
                        "type": "theorem",
                        "statement": "Theorem referencing target.",
                        "line_number": 2,
                        "references": [
                            {
                                "raw": "Lemma 1",
                                "kind": "absolute",
                                "target": "1",
                                "target_collection": "statements",
                                "target_index": 0,
                            }
                        ],
                    },
                ],
            )
            part_file = self._write_part(
                model_dir,
                paper_id,
                [
                    {"type": "lemma", "statement": "Target lemma."},
                    {"type": "theorem", "statement": "Theorem referencing target."},
                ],
            )
            self._write_resolved(
                model_dir,
                [
                    {
                        "index": 0,
                        "part_file": part_file.name,
                        "part_statement_index": 0,
                        "references": [],
                    },
                    {
                        "index": 1,
                        "part_file": part_file.name,
                        "part_statement_index": 99,
                        "references": [
                            {"raw": "Lemma 1", "kind": "absolute", "resolved_index": 0}
                        ],
                    },
                ],
            )

            report = self._verify(
                root=root, paper_id=paper_id, statements_path=statements_path
            )
            theorem_diff = report["matches"][1]["reference_comparison"]
            self.assertEqual(theorem_diff["reason"], "resolved_statement_missing")
            self.assertEqual(theorem_diff["missing_total"], 1)
            self.assertEqual(theorem_diff["missing_link_total"], 1)

    def test_reference_analysis_handles_equation_reference_links(self) -> None:
        equation_ref = {
            "raw": "(2.1)",
            "kind": "absolute",
            "target_collection": "ref_objects",
            "target_index": 0,
        }
        equation_objects = [
            {
                "index": 0,
                "object_type": "equation",
                "display_number": "2.1",
                "latex_label": "eq:main",
            }
        ]
        cases = [
            (
                "equation-linked-statement",
                "Theorem with equation reference.",
                equation_ref,
                equation_objects,
                {
                    "raw": "(2.1)",
                    "kind": "absolute",
                    "equation_link": {
                        "status": "linked_statement",
                        "equation_labels": ["2.1"],
                        "linked_statement_indices": [0],
                    },
                },
                {
                    "found_total": 1,
                    "gold_link_total": 1,
                    "correct_link_total": 1,
                },
            ),
            (
                "equation-unresolved-link",
                "Theorem with equation reference.",
                equation_ref,
                equation_objects,
                {
                    "raw": "(2.1)",
                    "kind": "absolute",
                    "equation_link": {
                        "status": "unresolved",
                        "equation_labels": ["2.1"],
                    },
                },
                {
                    "found_total": 1,
                    "correct_link_total": 0,
                    "missing_link_total": 1,
                },
            ),
            (
                "raw-equation-label-mention-only",
                "Theorem with raw equation label.",
                {
                    "raw": "\\eqref{eq:foo}",
                    "kind": "absolute",
                    "target_collection": "statements",
                    "target_index": 0,
                },
                [],
                {"raw": "\\eqref{eq:foo}", "kind": "absolute"},
                {
                    "gold_total": 1,
                    "found_total": 1,
                    "gold_link_total": 0,
                    "gold_link_unavailable_total": 1,
                },
            ),
        ]

        for index, (
            case_id,
            statement_text,
            gold_reference,
            ref_objects,
            predicted_reference,
            expected_summary,
        ) in enumerate(cases):
            with self.subTest(case_id=case_id):
                with tempfile.TemporaryDirectory() as tmpdir:
                    root = Path(tmpdir)
                    paper_id = f"9999.1004{index}"
                    data_dir, model_dir = self._paper_paths(root, "1-100", paper_id)
                    statements_path = self._write_statements(
                        data_dir,
                        paper_id,
                        [
                            {
                                "type": "theorem",
                                "statement": statement_text,
                                "line_number": 1,
                                "references": [gold_reference],
                            }
                        ],
                        ref_objects=ref_objects,
                    )
                    part_file = self._write_part(
                        model_dir,
                        paper_id,
                        [{"type": "theorem", "statement": statement_text}],
                    )
                    self._write_resolved(
                        model_dir,
                        [
                            {
                                "index": 0,
                                "part_file": part_file.name,
                                "part_statement_index": 0,
                                "references": [predicted_reference],
                            }
                        ],
                    )

                    report = self._verify(
                        root=root,
                        paper_id=paper_id,
                        statements_path=statements_path,
                    )
                    ref_summary = report["reference_analysis"]["summary"]
                    for key, expected in expected_summary.items():
                        self.assertEqual(ref_summary[key], expected)


if __name__ == "__main__":
    unittest.main()
