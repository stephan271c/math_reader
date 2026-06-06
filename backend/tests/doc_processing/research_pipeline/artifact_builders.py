from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from doc_processing.research_pipeline.llm_artifacts.model_paths import (
    llm_output_path_for_reference_audit,
    sanitize_model_name,
)


class PaperArtifactBuilder:
    def __init__(self, root: Path) -> None:
        self.root = root

    def processed_root(self) -> Path:
        return self.root / "processed_output"

    def data_root(self) -> Path:
        return self.root / "data"

    def data_paper_dir(self, paper_id: str, *, bucket: str = "1-100") -> Path:
        path = self.data_root() / bucket / paper_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def llm_output_dir(self, paper_id: str, *, bucket: str = "1-100") -> Path:
        path = self.processed_root() / bucket / paper_id / "llm_output"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def model_dir(
        self,
        paper_id: str,
        model: str = "GLM-5",
        *,
        bucket: str = "1-100",
    ) -> Path:
        path = self.llm_output_dir(paper_id, bucket=bucket) / sanitize_model_name(model)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def write_llm_part(
        self,
        directory: Path,
        name: str,
        response: list[dict[str, Any]] | object,
        *,
        source_file: str = "dummy.md",
        model: str = "glm-5",
        usage: dict[str, Any] | None = None,
        normalize_response: bool = True,
    ) -> Path:
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "source_file": source_file,
            "model": model,
            "usage": usage or {},
            "reasoning": [],
            "response": self._normalize_response(response)
            if normalize_response
            else response,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    def write_model_part(
        self,
        paper_id: str,
        response: list[dict[str, Any]] | object,
        *,
        part_num: int = 1,
        model: str = "GLM-5",
        bucket: str = "1-100",
        source_file: str = "dummy.md",
        normalize_response: bool = True,
    ) -> Path:
        return self.write_llm_part(
            self.model_dir(paper_id, model=model, bucket=bucket),
            f"{paper_id}_part_{part_num:03d}.json",
            response,
            source_file=source_file,
            model=model,
            normalize_response=normalize_response,
        )

    def write_gold_statements(
        self,
        paper_id: str,
        statements: list[dict[str, Any]],
        *,
        bucket: str = "1-100",
        ref_objects: list[dict[str, Any]] | None = None,
        source_files: list[str] | None = None,
    ) -> Path:
        path = self.data_paper_dir(paper_id, bucket=bucket) / "statements.json"
        payload = {
            "paper_id": paper_id,
            "source_files": source_files
            if source_files is not None
            else [f"{paper_id}.tex"],
            "statements": statements,
            "ref_objects": ref_objects or [],
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    def write_resolved_statements(
        self,
        model_dir: Path,
        statements: list[dict[str, Any]],
        *,
        summary: dict[str, Any] | None = None,
        name: str = "resolved_statements.json",
    ) -> Path:
        path = model_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"statements": statements, "summary": summary or {}}
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    def write_reference_audit(
        self,
        source_part_file: Path,
        results: list[dict[str, Any]],
        *,
        audit_model: str = "reference-audit-GLM-5",
        source_part_file_value: str | None = None,
    ) -> Path:
        path = llm_output_path_for_reference_audit(source_part_file, audit_model)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "source_part_file": source_part_file_value
            if source_part_file_value is not None
            else str(source_part_file),
            "results": results,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    def create_paper_with_bbox(
        self,
        paper_id: str,
        *,
        pages: list[list[dict[str, Any]]],
        split_text: str = "dummy split content",
    ) -> tuple[Path, Path]:
        paper_dir = self.root / paper_id
        split_dir = paper_dir / "split"
        split_dir.mkdir(parents=True, exist_ok=True)

        source_path = split_dir / f"{paper_id}_part_001.md"
        source_path.write_text(split_text, encoding="utf-8")

        bbox_path = paper_dir / f"{paper_id}.json"
        canonical_pages = [
            [self._canonical_bbox_block(block) for block in page] for page in pages
        ]
        bbox_path.write_text(json.dumps(canonical_pages, indent=2), encoding="utf-8")
        return source_path, bbox_path

    def _normalize_response(self, response: object) -> object:
        if not isinstance(response, list):
            return response
        return [
            self._normalized_statement(statement)
            if isinstance(statement, dict)
            else statement
            for statement in response
        ]

    def _normalized_statement(self, statement: dict[str, Any]) -> dict[str, Any]:
        statement_type = statement.get("type")
        label = statement.get("author_label") or statement.get("system_number") or ""
        references = statement.get("references")
        return {
            "type": statement_type if isinstance(statement_type, str) else "Theorem",
            "author_label": statement.get("author_label"),
            "system_number": statement.get("system_number"),
            "inferred": bool(statement.get("inferred", False)),
            "statement": statement.get("statement")
            if isinstance(statement.get("statement"), str)
            else f"{statement_type or 'Theorem'} {label}".strip(),
            "proof": statement.get("proof")
            if isinstance(statement.get("proof"), str)
            else None,
            "equations": statement.get("equations")
            if isinstance(statement.get("equations"), list)
            else [],
            "references": [self._normalized_reference(ref) for ref in references]
            if isinstance(references, list)
            else [],
        }

    def _normalized_reference(self, ref: object) -> object:
        if not isinstance(ref, dict):
            return ref
        if ref.get("kind") not in {"absolute", "relative", "semantic"}:
            return ref
        return {
            "raw": str(ref.get("raw") or ""),
            "kind": ref["kind"],
            "citation": ref.get("citation")
            if isinstance(ref.get("citation"), str)
            else None,
            "target": ref.get("target") if isinstance(ref.get("target"), str) else None,
        }

    def _canonical_bbox_block(self, block: dict[str, Any]) -> dict[str, Any]:
        result = dict(block)
        bbox = result.get("bbox_2d")
        if isinstance(bbox, list) and len(bbox) == 4 and not result.get("polygon"):
            x0, y0, x1, y1 = bbox
            result["polygon"] = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
        return result
