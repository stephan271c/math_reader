from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class PaperArtifactBuilder:
    def __init__(self, root: Path) -> None:
        self.root = root

    def resolver_llm_output_dir(self, model: str = "GLM-5") -> Path:
        path = self.root / "llm_output" / model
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
            "finish_reason": None,
            "reasoning": [],
            "raw_response_chars": 0,
            "response": self._normalize_response(response)
            if normalize_response
            else response,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    def write_canonical_llm_part(
        self,
        directory: Path,
        name: str,
        response: list[dict[str, Any]],
        *,
        source_file: str = "paper_part_001.md",
        model: str = "GLM-5",
    ) -> Path:
        required = {
            "type",
            "author_label",
            "system_number",
            "inferred",
            "statement",
            "proof",
            "equations",
            "references",
        }
        for index, statement in enumerate(response):
            missing = required - statement.keys()
            if missing:
                raise ValueError(
                    f"canonical response[{index}] is missing: {sorted(missing)}"
                )
        return self.write_llm_part(
            directory,
            name,
            response,
            source_file=source_file,
            model=model,
            normalize_response=False,
        )

    def write_raw_llm_part(
        self,
        directory: Path,
        name: str,
        response: object,
        *,
        source_file: str = "paper_part_001.md",
        model: str = "GLM-5",
    ) -> Path:
        """Write intentionally malformed/unvalidated provider output."""

        return self.write_llm_part(
            directory,
            name,
            response,
            source_file=source_file,
            model=model,
            normalize_response=False,
        )

    def write_split_source(
        self,
        paper_id: str,
        part_name: str,
        *,
        text: str = "dummy split content",
    ) -> Path:
        split_dir = self.root / paper_id / "split"
        split_dir.mkdir(parents=True, exist_ok=True)
        source_path = split_dir / part_name
        source_path.write_text(text, encoding="utf-8")
        return source_path

    def create_paper_with_bbox(
        self,
        paper_id: str,
        *,
        pages: list[list[dict[str, Any]]],
        split_text: str = "dummy split content",
    ) -> tuple[Path, Path]:
        paper_dir = self.root / paper_id
        source_path = self.write_split_source(
            paper_id,
            f"{paper_id}_part_001.md",
            text=split_text,
        )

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
