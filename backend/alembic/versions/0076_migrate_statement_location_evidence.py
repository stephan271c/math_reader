"""migrate statement location evidence to the coarse application contract

Revision ID: 0076_statement_location_v5
Revises: 0075_index_wikipedia

The v5 representation is intentionally lossy.  This revision freezes the v4
admission and capability policy locally so later application-policy changes do
not change historical migration behavior.
"""

from __future__ import annotations

from math import isfinite
from typing import Any

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision = "0076_statement_location_v5"
down_revision = "0075_index_wikipedia"
branch_labels = None
depends_on = None

_V4_SCHEMA = "statement-location-v4"
_V4_POLICY = "statement-location-ordered-v1"
_V5_SCHEMA = "statement-location-v5"
_MAX_ATOMS = 16
_MAX_ANOMALIES = 16
_MAX_REGIONS = 64
_METHODS = frozenset(
    {
        "exact_raw",
        "exact_normalized",
        "aligned_two_sided",
        "bounded_one_sided",
        "weak_interval",
    }
)
_CANONICAL_METHODS = frozenset({"exact_raw", "exact_normalized", "aligned_two_sided"})
_METHOD_STRENGTH = {
    "exact_raw": 0,
    "exact_normalized": 1,
    "aligned_two_sided": 2,
    "bounded_one_sided": 3,
    "weak_interval": 4,
}
_BOUNDARIES = frozenset(
    {
        "raw_exact",
        "case_insensitive_exact",
        "whitespace_exact",
        "normalized_token",
        "ordered_alignment",
        "prefix_anchor",
        "suffix_anchor",
        "proof_boundary",
        "next_statement",
        "previous_statement",
        "paragraph_boundary",
        "part_boundary",
        "matched_interval",
        "none",
    }
)
_BLOCKING_ANOMALIES = frozenset(
    {"structural_page_gap", "short_mismatch_without_structural_bounds"}
)
_V4_KEYS = frozenset({"schema_version", "policy_id", "atoms"})
_V4_ATOM_KEYS = frozenset(
    {
        "source_kind",
        "span",
        "method",
        "boundary_evidence",
        "canonical",
        "fragment_shape",
        "source_order",
        "anomalies",
        "tie_count",
        "candidate_truncated",
        "atomic_chunk_protection",
        "pdf_regions",
        "line_regions",
    }
)


def _json_type(dialect_name: str) -> sa.types.TypeEngine[Any]:
    return postgresql.JSONB() if dialect_name == "postgresql" else sa.JSON()


def _statements(json_type: sa.types.TypeEngine[Any]) -> sa.TableClause:
    return sa.table(
        "document_statements",
        sa.column("id", sa.Uuid()),
        sa.column("statement_index", sa.Integer()),
        sa.column("markdown_start_offset", sa.Integer()),
        sa.column("markdown_end_offset", sa.Integer()),
        sa.column("proof_markdown_start_offset", sa.Integer()),
        sa.column("proof_markdown_end_offset", sa.Integer()),
        sa.column("statement_location_json", json_type),
        sa.column("proof_location_json", json_type),
    )


def _strict_non_negative_int(value: object, *, path: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{path} must be a strict non-negative integer")
    return value


def _mapping(value: object, *, path: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{path} must be an object")
    return value


def _exact_mapping(value: object, *, keys: frozenset[str], path: str) -> dict[str, Any]:
    result = _mapping(value, path=path)
    if frozenset(result) != keys:
        raise ValueError(f"{path} has an unsupported field vocabulary")
    return result


def _span(value: object, *, path: str) -> dict[str, int]:
    result = _exact_mapping(
        value,
        keys=frozenset({"start_offset", "end_offset"}),
        path=path,
    )
    start = _strict_non_negative_int(result["start_offset"], path=f"{path}.start")
    end = _strict_non_negative_int(result["end_offset"], path=f"{path}.end")
    if start >= end:
        raise ValueError(f"{path} must be a non-empty half-open span")
    return {"start_offset": start, "end_offset": end}


def _bbox(value: object, *, path: str) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError(f"{path} must contain four numeric values")
    output: list[float] = []
    for item in value:
        if not isinstance(item, (int, float)) or isinstance(item, bool):
            raise ValueError(f"{path} must contain four numeric values")
        number = float(item)
        if not isfinite(number):
            raise ValueError(f"{path} must contain finite values")
        output.append(number)
    x0, y0, x1, y1 = output
    if x0 > x1 or y0 > y1:
        raise ValueError(f"{path} has reversed bounds")
    return output


def _pdf_regions(value: object, *, path: str) -> list[dict[str, object]]:
    if not isinstance(value, list) or len(value) > _MAX_REGIONS:
        raise ValueError(f"{path} must be a bounded list")
    output: list[dict[str, object]] = []
    for index, raw in enumerate(value):
        item_path = f"{path}[{index}]"
        item = _mapping(raw, path=item_path)
        if "page_index" not in item or "bbox_2d" not in item:
            raise ValueError(f"{item_path} lacks required geometry")
        region = {
            "page_index": _strict_non_negative_int(
                item["page_index"], path=f"{item_path}.page_index"
            ),
            "bbox_2d": _bbox(item["bbox_2d"], path=f"{item_path}.bbox_2d"),
        }
        if region not in output:
            output.append(region)
    return output


def _optional_index(item: dict[str, Any], key: str, *, path: str) -> int | None:
    if key not in item:
        return None
    return _strict_non_negative_int(item[key], path=f"{path}.{key}")


def _line_regions(value: object, *, path: str) -> list[dict[str, object]]:
    if not isinstance(value, list) or len(value) > _MAX_REGIONS:
        raise ValueError(f"{path} must be a bounded list")
    output: list[dict[str, object]] = []
    for index, raw in enumerate(value):
        item_path = f"{path}[{index}]"
        item = _mapping(raw, path=item_path)
        if "page_index" not in item:
            raise ValueError(f"{item_path}.page_index is required")
        bbox = (
            None
            if item.get("bbox_2d") is None
            else _bbox(item["bbox_2d"], path=f"{item_path}.bbox_2d")
        )
        global_line = _optional_index(item, "global_line_index", path=item_path)
        block = _optional_index(item, "block_index", path=item_path)
        line = _optional_index(item, "line_index", path=item_path)
        if (block is None) != (line is None):
            raise ValueError(f"{item_path} has incomplete block/line identity")
        if bbox is None and global_line is None and block is None:
            raise ValueError(f"{item_path} has no usable geometry or identity")
        region: dict[str, object] = {
            "page_index": _strict_non_negative_int(
                item["page_index"], path=f"{item_path}.page_index"
            ),
            "bbox_2d": bbox,
        }
        if global_line is not None:
            region["global_line_index"] = global_line
        if block is not None:
            region["block_index"] = block
            region["line_index"] = line
        if region not in output:
            output.append(region)
    return output


def _highlight_eligible(atom: dict[str, Any]) -> bool:
    return _BLOCKING_ANOMALIES.isdisjoint(atom["anomalies"])


def _atomic_eligible(atom: dict[str, Any]) -> bool:
    return (
        _highlight_eligible(atom)
        and atom["tie_count"] <= 1
        and not atom["candidate_truncated"]
    )


def _v4_atom(value: object, *, expected_source_kind: str, path: str) -> dict[str, Any]:
    atom = _exact_mapping(value, keys=_V4_ATOM_KEYS, path=path)
    if atom["source_kind"] != expected_source_kind:
        raise ValueError(f"{path}.source_kind disagrees with its column")
    if atom["method"] not in _METHODS:
        raise ValueError(f"{path}.method is unsupported")
    boundaries = _exact_mapping(
        atom["boundary_evidence"],
        keys=frozenset({"start", "end"}),
        path=f"{path}.boundary_evidence",
    )
    if boundaries["start"] not in _BOUNDARIES or boundaries["end"] not in _BOUNDARIES:
        raise ValueError(f"{path}.boundary_evidence is unsupported")
    canonical = atom["canonical"]
    if not isinstance(canonical, bool):
        raise ValueError(f"{path}.canonical must be boolean")
    fragment_shape = atom["fragment_shape"]
    if fragment_shape not in {None, "prefix", "suffix", "internal"}:
        raise ValueError(f"{path}.fragment_shape is unsupported")
    if canonical and (
        atom["method"] not in _CANONICAL_METHODS or fragment_shape is not None
    ):
        raise ValueError(f"{path} has contradictory canonical evidence")
    source_order = _strict_non_negative_int(
        atom["source_order"], path=f"{path}.source_order"
    )
    tie_count = _strict_non_negative_int(atom["tie_count"], path=f"{path}.tie_count")
    if not isinstance(atom["candidate_truncated"], bool) or not isinstance(
        atom["atomic_chunk_protection"], bool
    ):
        raise ValueError(f"{path} has invalid capability evidence")
    anomalies = atom["anomalies"]
    if (
        not isinstance(anomalies, list)
        or len(anomalies) > _MAX_ANOMALIES
        or any(not isinstance(item, str) or not item for item in anomalies)
        or len(set(anomalies)) != len(anomalies)
    ):
        raise ValueError(f"{path}.anomalies is invalid")
    result = {
        "source_kind": expected_source_kind,
        "span": _span(atom["span"], path=f"{path}.span"),
        "method": atom["method"],
        "canonical": canonical,
        "source_order": source_order,
        "anomalies": anomalies,
        "tie_count": tie_count,
        "candidate_truncated": atom["candidate_truncated"],
        "atomic_chunk_protection": atom["atomic_chunk_protection"],
        "pdf_regions": _pdf_regions(atom["pdf_regions"], path=f"{path}.pdf_regions"),
        "line_regions": _line_regions(
            atom["line_regions"], path=f"{path}.line_regions"
        ),
    }
    expected_atomic = _atomic_eligible(result)
    if result["atomic_chunk_protection"] and not expected_atomic:
        raise ValueError(f"{path}.atomic_chunk_protection is unsafe")
    if canonical and result["atomic_chunk_protection"] != expected_atomic:
        raise ValueError(f"{path}.atomic_chunk_protection contradicts v4 policy")
    return result


def _atom_strength(atom: dict[str, Any]) -> tuple[int, ...]:
    return (
        0 if atom["canonical"] else 1,
        _METHOD_STRENGTH[atom["method"]],
        0 if atom["atomic_chunk_protection"] else 1,
        atom["tie_count"],
        1 if atom["candidate_truncated"] else 0,
        len(atom["anomalies"]),
        atom["source_order"],
    )


def _normalized_atoms(atoms: list[dict[str, Any]]) -> list[dict[str, Any]]:
    strongest: dict[tuple[str, int, int], dict[str, Any]] = {}
    for atom in atoms:
        span = atom["span"]
        key = (atom["source_kind"], span["start_offset"], span["end_offset"])
        current = strongest.get(key)
        if current is None or _atom_strength(atom) < _atom_strength(current):
            strongest[key] = atom
    return sorted(
        strongest.values(),
        key=lambda atom: (
            atom["span"]["start_offset"],
            atom["span"]["end_offset"],
            *_atom_strength(atom),
        ),
    )


def _contains(owner: dict[str, int], child: dict[str, int]) -> bool:
    return (
        owner["start_offset"] <= child["start_offset"]
        and child["end_offset"] <= owner["end_offset"]
    )


def _coarse_v5(
    value: object,
    *,
    expected_source_kind: str,
    canonical_offsets: tuple[int | None, int | None],
) -> dict[str, object]:
    payload = _exact_mapping(value, keys=_V4_KEYS, path="location")
    if payload["schema_version"] != _V4_SCHEMA or payload["policy_id"] != _V4_POLICY:
        raise ValueError("location has an unsupported v4 schema or policy")
    raw_atoms = payload["atoms"]
    if not isinstance(raw_atoms, list) or len(raw_atoms) > _MAX_ATOMS:
        raise ValueError("location.atoms must be a bounded list")
    atoms = _normalized_atoms(
        [
            _v4_atom(
                atom,
                expected_source_kind=expected_source_kind,
                path=f"location.atoms[{index}]",
            )
            for index, atom in enumerate(raw_atoms)
        ]
    )
    canonical_atoms = [atom for atom in atoms if atom["canonical"]]
    start, end = canonical_offsets
    if (start is None) != (end is None):
        raise ValueError("canonical offset columns are incomplete")
    if start is None:
        if canonical_atoms:
            raise ValueError("canonical atom has no canonical offset columns")
    elif len(canonical_atoms) != 1 or canonical_atoms[0]["span"] != {
        "start_offset": start,
        "end_offset": end,
    }:
        raise ValueError("canonical atom does not equal canonical offset columns")

    text_locations: list[dict[str, object]] = []
    geometry_slices: list[dict[str, object]] = []
    if canonical_atoms:
        canonical = canonical_atoms[0]
        text_locations.append(
            {
                "source_kind": expected_source_kind,
                "span": canonical["span"],
                "role": "canonical",
                "source_order": canonical["source_order"],
                "navigation": _highlight_eligible(canonical),
                "atomic_chunk_protection": canonical["atomic_chunk_protection"],
            }
        )
        for atom in atoms:
            if (
                _atomic_eligible(atom)
                and _contains(canonical["span"], atom["span"])
                and (atom["pdf_regions"] or atom["line_regions"])
            ):
                geometry_slices.append(
                    {
                        "text_location_index": 0,
                        "span": atom["span"],
                        "pdf_regions": atom["pdf_regions"],
                        "line_regions": atom["line_regions"],
                    }
                )
    else:
        for atom in sorted(
            (atom for atom in atoms if _atomic_eligible(atom)),
            key=lambda atom: (
                atom["source_order"],
                atom["span"]["start_offset"],
                atom["span"]["end_offset"],
            ),
        ):
            location_index = len(text_locations)
            text_locations.append(
                {
                    "source_kind": expected_source_kind,
                    "span": atom["span"],
                    "role": "best_effort",
                    "source_order": atom["source_order"],
                    "navigation": True,
                    "atomic_chunk_protection": atom["atomic_chunk_protection"],
                }
            )
            if atom["pdf_regions"] or atom["line_regions"]:
                geometry_slices.append(
                    {
                        "text_location_index": location_index,
                        "span": atom["span"],
                        "pdf_regions": atom["pdf_regions"],
                        "line_regions": atom["line_regions"],
                    }
                )
    return {
        "schema_version": _V5_SCHEMA,
        "text_locations": text_locations,
        "geometry_slices": geometry_slices,
    }


def upgrade() -> None:
    bind = op.get_bind()
    statements = _statements(_json_type(bind.dialect.name))
    rows = list(
        bind.execute(
            sa.select(
                statements.c.id,
                statements.c.statement_index,
                statements.c.markdown_start_offset,
                statements.c.markdown_end_offset,
                statements.c.proof_markdown_start_offset,
                statements.c.proof_markdown_end_offset,
                statements.c.statement_location_json,
                statements.c.proof_location_json,
            )
        )
    )
    updates: list[tuple[object, dict[str, object]]] = []
    for row in rows:
        values: dict[str, object] = {}
        for field, source_kind, offsets in (
            (
                "statement_location_json",
                "statement",
                (row.markdown_start_offset, row.markdown_end_offset),
            ),
            (
                "proof_location_json",
                "proof",
                (row.proof_markdown_start_offset, row.proof_markdown_end_offset),
            ),
        ):
            value = getattr(row, field)
            if value is None:
                continue
            try:
                values[field] = _coarse_v5(
                    value,
                    expected_source_kind=source_kind,
                    canonical_offsets=offsets,
                )
            except (TypeError, ValueError) as exc:
                raise RuntimeError(
                    f"document statement {row.id} index {row.statement_index} "
                    f"{field} cannot migrate from v4: {exc}"
                ) from exc
        if values:
            updates.append((row.id, values))

    # Audit every v4 payload before changing the first row.
    for statement_id, values in updates:
        bind.execute(
            statements.update().where(statements.c.id == statement_id).values(**values)
        )


def downgrade() -> None:
    """Discard lossy v5 evidence; canonical offsets and row geometry survive."""

    bind = op.get_bind()
    statements = _statements(_json_type(bind.dialect.name))
    rows = list(
        bind.execute(
            sa.select(
                statements.c.id,
                statements.c.statement_location_json,
                statements.c.proof_location_json,
            )
        )
    )
    for row in rows:
        values: dict[str, object] = {}
        for field in ("statement_location_json", "proof_location_json"):
            value = getattr(row, field)
            if isinstance(value, dict) and value.get("schema_version") == _V5_SCHEMA:
                values[field] = sa.null()
        if values:
            bind.execute(
                statements.update().where(statements.c.id == row.id).values(**values)
            )
