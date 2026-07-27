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
from doc_processing.research_pipeline.s06_analysis.statement_verifier.io import (
    load_gold_paper,
)
from doc_processing.research_pipeline.s06_analysis.statement_verifier.report import (
    resolve_report_path,
)

from ._verify_gold_set_support import VerifyGoldSetTestCase


class IoSchemaTests(VerifyGoldSetTestCase):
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

    def test_gold_reference_schema_shape_errors_include_precise_paths(self) -> None:
        cases = [
            (
                "references-non-list",
                [
                    {
                        "type": "definition",
                        "statement": "alpha beta gamma",
                        "references": {"raw": "Lemma 1"},
                    }
                ],
                [],
                "statements[1].references",
                "statements[1].references",
            ),
            (
                "references-item-non-mapping",
                [
                    {
                        "type": "definition",
                        "statement": "alpha beta gamma",
                        "references": ["bad"],
                    }
                ],
                [],
                "statements[1].references[0]",
                "statements[1].references[0]",
            ),
            (
                "ref-objects-item-non-mapping",
                [{"type": "definition", "statement": "alpha beta gamma"}],
                ["bad"],
                "ref_objects[0]",
                "ref_objects[0]",
            ),
            (
                "ref-objects-non-list",
                [{"type": "definition", "statement": "alpha beta gamma"}],
                {"index": 0},
                "ref_objects",
                "ref_objects must be a list",
            ),
        ]

        for index, (
            case_id,
            statements,
            ref_objects,
            expected_path,
            expected_error,
        ) in enumerate(cases):
            with self.subTest(case_id=case_id):
                with tempfile.TemporaryDirectory() as tmpdir:
                    root = Path(tmpdir)
                    paper_id = f"9999.00010{index}"
                    data_dir, _llm_output_dir = self._paper_paths(
                        root, "1-100", paper_id
                    )
                    path = data_dir / "statements.json"
                    path.write_text(
                        json.dumps(
                            {
                                "paper_id": paper_id,
                                "source_files": [f"{paper_id}.tex"],
                                "statements": statements,
                                "ref_objects": ref_objects,
                            }
                        ),
                        encoding="utf-8",
                    )

                    with self.assertRaises(ParseabilityError) as ctx:
                        load_gold_paper(path)

                    self.assertIn(expected_path, ctx.exception.errors[0]["error"])
                    self.assertIn(expected_error, ctx.exception.errors[0]["error"])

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
