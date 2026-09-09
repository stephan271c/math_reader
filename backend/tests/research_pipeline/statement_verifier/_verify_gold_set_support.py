import json
from pathlib import Path
import unittest

from doc_processing.latex_utils.statements.normalization import normalize_statement_text
from research_pipeline.s06_analysis.statement_verifier.types import (
    Candidate,
    CandidateReport,
    CoverageMetrics,
    GoldStatement,
    MatchResult,
    tokenize_norm,
)
from tests.research_pipeline.artifact_builders import (
    PaperArtifactBuilder,
)


class VerifyGoldSetTestCase(unittest.TestCase):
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
        PaperArtifactBuilder(llm_output_dir).write_raw_llm_part(
            llm_output_dir,
            f"{paper_id}_part_{part_num:03d}.json",
            response,
            source_file="dummy.md",
            model="dummy",
        )

    def _mk_gold(self, idx: int, statement_type: str, text: str) -> GoldStatement:
        norm = normalize_statement_text(text)
        return GoldStatement(
            index=idx,
            statement_type=statement_type,
            content_raw=text,
            content_norm=norm,
            tokens=tokenize_norm(norm),
            normalized_char_count=len(norm),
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
            normalized_char_count=len(norm),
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
            reference_candidate=best_same_type_candidate,
            best_same_type_candidate=best_same_type_candidate,
            best_cross_type_candidate=None,
        )
