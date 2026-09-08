"""Rectangle-local Markdown context projection for PDF/OCR alignment."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

from doc_processing.markdown.parsing import split_markdown_sentences

from ..layout_region_types import (
    ContextEnvelopeKind,
    MarkdownBlockSpan,
    TextSpanBounds,
)
from doc_processing.matching.normalization import RenderedAlignmentTokens

from .ordered_alignment import ordered_alignment_evidence

_DISPLAY_MATH_RE = re.compile(
    r"\$\$(?:.|\n)*?\$\$|\\\[(?:.|\n)*?\\\]|"
    r"\\begin\{(?P<env>equation\*?|align\*?|gather\*?|multline\*?)\}"
    r"(?:.|\n)*?\\end\{(?P=env)\}",
    re.MULTILINE,
)

_STRUCTURE_BONUS: dict[ContextEnvelopeKind, float] = {
    "core": 0.0,
    "formula_environment": 18.0,
    "containing_sentence": 12.0,
    "adjacent_sentences": 8.0,
    "ocr_block": 4.0,
}
_EXTRA_TOKEN_PENALTY = 0.25


@dataclass(frozen=True, slots=True)
class ProjectedAlignmentContext:
    core: TextSpanBounds
    envelope: TextSpanBounds
    envelope_kind: ContextEnvelopeKind


@dataclass(frozen=True, slots=True)
class LocalContextScore:
    """Asymmetric utility for one local envelope around an established core."""

    span: TextSpanBounds
    kind: ContextEnvelopeKind
    supported_source_tokens: int
    missing_source_tokens: int
    substitutions: int
    extra_candidate_tokens: int
    utility: float

    @property
    def sort_key(self) -> tuple[int, int, float, int, int, int]:
        return (
            self.supported_source_tokens,
            -self.missing_source_tokens,
            self.utility,
            -self.substitutions,
            -self.extra_candidate_tokens,
            -(self.span.end - self.span.start),
        )


def _owner_block(
    block_spans: Sequence[MarkdownBlockSpan],
    start: int,
    end: int,
) -> MarkdownBlockSpan | None:
    containing = [
        block_span
        for block_span in block_spans
        if block_span.start <= start < end <= block_span.end
    ]
    return min(containing, key=lambda item: item.end - item.start, default=None)


def _formula_spans(text: str, *, start: int, end: int) -> list[TextSpanBounds]:
    return [
        TextSpanBounds(start + match.start(), start + match.end())
        for match in _DISPLAY_MATH_RE.finditer(text[start:end])
    ]


def _sentence_spans(text: str, block: MarkdownBlockSpan) -> list[TextSpanBounds]:
    local = text[block.start : block.end]
    return [
        TextSpanBounds(block.start + item.start, block.start + item.end)
        for item in split_markdown_sentences(local)
    ]


class PreparedContextProjection:
    """Page-lifetime rendered tokens and block structure for context projection."""

    def __init__(self, markdown: str) -> None:
        self.markdown = markdown
        self._structure: dict[
            tuple[int, int], tuple[list[TextSpanBounds], list[TextSpanBounds]]
        ] = {}
        self._source_tokens: dict[str, RenderedAlignmentTokens] = {}
        self._envelope_tokens: dict[tuple[int, int], RenderedAlignmentTokens] = {}

    def _structure_for(
        self, block: MarkdownBlockSpan
    ) -> tuple[list[TextSpanBounds], list[TextSpanBounds]]:
        key = (block.start, block.end)
        if key not in self._structure:
            self._structure[key] = (
                _formula_spans(self.markdown, start=block.start, end=block.end),
                _sentence_spans(self.markdown, block),
            )
        return self._structure[key]

    def project(
        self,
        *,
        block_spans: Sequence[MarkdownBlockSpan],
        core_start: int,
        core_end: int,
        pdf_text: str,
    ) -> ProjectedAlignmentContext:
        """Choose rectangle-local Markdown without crossing the owning OCR block."""
        core = TextSpanBounds(core_start, core_end)
        block = _owner_block(block_spans, core_start, core_end)
        if block is None:
            return ProjectedAlignmentContext(core, core, "core")

        formulas, sentences = self._structure_for(block)
        source = self._source_tokens.get(pdf_text)
        if source is None:
            source = RenderedAlignmentTokens.from_text(pdf_text)
            self._source_tokens[pdf_text] = source

        candidates: list[tuple[TextSpanBounds, ContextEnvelopeKind]] = [(core, "core")]
        candidates.extend(
            (span, "formula_environment")
            for span in formulas
            if span.start <= core.start < core.end <= span.end
        )
        candidates.extend(
            (span, "containing_sentence")
            for span in sentences
            if span.start <= core.start < core.end <= span.end
        )
        candidates.extend(
            (
                TextSpanBounds(sentences[index].start, sentences[index + 1].end),
                "adjacent_sentences",
            )
            for index in range(len(sentences) - 1)
            if sentences[index].start <= core.start
            and core.end <= sentences[index + 1].end
            and not any(
                sentence.start <= core.start < core.end <= sentence.end
                for sentence in sentences[index : index + 2]
            )
        )
        if len(sentences) <= 1:
            candidates.append((TextSpanBounds(block.start, block.end), "ocr_block"))

        deduped: dict[tuple[int, int], tuple[TextSpanBounds, ContextEnvelopeKind]] = {}
        for span, kind in candidates:
            previous = deduped.get((span.start, span.end))
            if (
                previous is None
                or _STRUCTURE_BONUS[kind] > _STRUCTURE_BONUS[previous[1]]
            ):
                deduped[(span.start, span.end)] = (span, kind)

        scored: list[LocalContextScore] = []
        for span, kind in deduped.values():
            key = (span.start, span.end)
            candidate = self._envelope_tokens.get(key)
            if candidate is None:
                candidate = RenderedAlignmentTokens.from_text(
                    self.markdown[span.start : span.end]
                )
                self._envelope_tokens[key] = candidate
            evidence = ordered_alignment_evidence(
                source.values,
                candidate.values,
                warnings=tuple(sorted(set(source.warnings) | set(candidate.warnings))),
            )
            extra = evidence.unexplained_candidate_tokens
            scored.append(
                LocalContextScore(
                    span=span,
                    kind=kind,
                    supported_source_tokens=evidence.supported_source_tokens,
                    missing_source_tokens=evidence.missing_source_tokens,
                    substitutions=evidence.substitutions,
                    extra_candidate_tokens=extra,
                    utility=_STRUCTURE_BONUS[kind] - _EXTRA_TOKEN_PENALTY * extra,
                )
            )
        best = max(scored, key=lambda item: item.sort_key)
        return ProjectedAlignmentContext(core, best.span, best.kind)


def project_candidate_context(
    *,
    document_markdown: str,
    block_spans: Sequence[MarkdownBlockSpan],
    core_start: int,
    core_end: int,
    pdf_text: str,
) -> ProjectedAlignmentContext:
    return PreparedContextProjection(document_markdown).project(
        block_spans=block_spans,
        core_start=core_start,
        core_end=core_end,
        pdf_text=pdf_text,
    )


__all__ = [
    "LocalContextScore",
    "ProjectedAlignmentContext",
    "PreparedContextProjection",
    "project_candidate_context",
]
