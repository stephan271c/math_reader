"""AUX-aware TeX text shared by identity matching and display projection."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import re

from doc_processing.latex_utils.references.commands import REF_COMMAND_RE
from .contracts import (
    ReferenceOwnerKind,
    TexExtractionResult,
    TexProofCandidate,
    TexReferenceMention,
    TexReferenceTarget,
    TexSourceSpan,
    TexStatement,
)


_OwnerKey = tuple[ReferenceOwnerKind, str]
_SpanKey = tuple[str, int, int]
_PLAIN_CITE_RE = re.compile(r"\\cite\*?\s*\{(?P<keys>[^{}]+)\}")


@dataclass(frozen=True, slots=True)
class RenderedTexMatchingProjection:
    """One derived matching string for every canonical statement and proof."""

    statement_text_by_id: Mapping[str, str]
    proof_text_by_id: Mapping[str, str]

    def statement_text(self, statement: TexStatement) -> str:
        return self.statement_text_by_id[statement.tex_id]

    def proof_text(self, proof: TexProofCandidate) -> str:
        return self.proof_text_by_id[proof.proof_id]


def _replacement_text(
    raw_tex: str,
    mentions: Sequence[TexReferenceMention],
    targets_by_id: Mapping[str, TexReferenceTarget],
) -> str | None:
    """Render one grouped raw command span, or conservatively abstain."""

    citation = _PLAIN_CITE_RE.fullmatch(raw_tex)
    if citation is not None:
        keys = tuple(key.strip() for key in citation.group("keys").split(","))
        if not keys or any(not key for key in keys):
            return None
        markers: list[str] = []
        for key in keys:
            key_rows = [row for row in mentions if row.citation_items == (key,)]
            target_ids = {target_id for row in key_rows for target_id in row.target_ids}
            if (
                len(key_rows) != 1
                or key_rows[0].command != "cite"
                or key_rows[0].resolution_status != "linked"
                or len(target_ids) != 1
            ):
                return None
            target = targets_by_id.get(next(iter(target_ids)))
            marker = (
                target.citation_marker.strip()
                if target is not None and isinstance(target.citation_marker, str)
                else ""
            )
            if not marker:
                return None
            markers.append(marker)
        if len(mentions) != len(keys):
            return None
        return f"[{', '.join(markers)}]"

    match = REF_COMMAND_RE.fullmatch(raw_tex)
    if match is None:
        return None
    parsed_command = match.group("cmd").lower()
    if match.group("star") is not None and parsed_command != "ref":
        return None
    parsed_labels = tuple(label for label in match.group("labels").split(",") if label)
    canonical_labels = tuple(
        dict.fromkeys(label for mention in mentions for label in mention.labels)
    )
    if not parsed_labels or parsed_labels != canonical_labels:
        return None

    commands = {mention.command for mention in mentions}
    if commands != {parsed_command} or parsed_command not in {"ref", "eqref"}:
        return None
    if any(mention.resolution_status != "linked" for mention in mentions):
        return None

    # One raw multi-label command produces multiple canonical rows with the same
    # span. Only exact duplicate rows for one label/target are printable here.
    labels = {label for mention in mentions for label in mention.labels}
    target_ids = {target_id for mention in mentions for target_id in mention.target_ids}
    if (
        len(labels) != 1
        or len(target_ids) != 1
        or any(len(mention.target_ids) != 1 for mention in mentions)
    ):
        return None

    target = targets_by_id.get(next(iter(target_ids)))
    if target is None or not isinstance(target.display_number, str):
        return None
    display_number = target.display_number.strip()
    if not display_number:
        return None
    return f"({display_number})" if next(iter(commands)) == "eqref" else display_number


def _render_owner(
    raw_tex: str,
    owner_span: TexSourceSpan,
    mentions: Sequence[TexReferenceMention],
    targets_by_id: Mapping[str, TexReferenceTarget],
) -> str:
    grouped: dict[_SpanKey, list[TexReferenceMention]] = defaultdict(list)
    for mention in mentions:
        grouped[
            (
                mention.span.source_file,
                mention.span.char_start,
                mention.span.char_end,
            )
        ].append(mention)

    replacements: list[tuple[int, int, str]] = []
    for (source_file, absolute_start, absolute_end), rows in grouped.items():
        relative_start = absolute_start - owner_span.char_start
        relative_end = absolute_end - owner_span.char_start
        raw_mentions = {mention.raw_tex for mention in rows}
        if (
            source_file != owner_span.source_file
            or relative_start < 0
            or relative_end <= relative_start
            or relative_end > len(raw_tex)
            or len(raw_mentions) != 1
            or raw_tex[relative_start:relative_end] != next(iter(raw_mentions))
        ):
            continue
        replacement = _replacement_text(next(iter(raw_mentions)), rows, targets_by_id)
        if replacement is not None:
            replacements.append((relative_start, relative_end, replacement))

    replacements.sort(key=lambda item: (item[0], item[1]))
    if any(
        current[0] < previous[1]
        for previous, current in zip(replacements, replacements[1:], strict=False)
    ):
        # Canonical command spans should never overlap. Full-owner abstention is
        # safer than applying only an arbitrary subset of conflicting evidence.
        return raw_tex

    rendered = raw_tex
    for start, end, replacement in reversed(replacements):
        rendered = f"{rendered[:start]}{replacement}{rendered[end:]}"
    return rendered


def build_rendered_tex_matching_projection(
    tex_result: TexExtractionResult,
) -> RenderedTexMatchingProjection:
    """Build the sole rendered-text projection from canonical graph facts."""

    targets_by_id = {
        target.target_id: target for target in tex_result.reference_targets
    }
    mentions_by_owner: dict[_OwnerKey, list[TexReferenceMention]] = defaultdict(list)
    for mention in tex_result.reference_mentions:
        mentions_by_owner[(mention.owner_kind, mention.owner_id)].append(mention)

    statement_texts = {
        statement.tex_id: _render_owner(
            statement.raw_tex,
            statement.span,
            mentions_by_owner.get(("statement", statement.tex_id), ()),
            targets_by_id,
        )
        for statement in tex_result.statements
    }
    proof_texts = {
        proof.proof_id: _render_owner(
            proof.raw_tex,
            proof.span,
            mentions_by_owner.get(("proof", proof.proof_id), ()),
            targets_by_id,
        )
        for proof in tex_result.proof_candidates
    }
    return RenderedTexMatchingProjection(statement_texts, proof_texts)


__all__ = [
    "RenderedTexMatchingProjection",
    "build_rendered_tex_matching_projection",
]
