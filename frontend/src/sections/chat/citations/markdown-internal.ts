import { CitationIndex } from "@/sections/chat/citations/citation-index";
import { sourceTokenMarkdown } from "@/sections/chat/citations/labels";
import type {
  CitationTarget,
  StatementCitationTarget,
} from "@/sections/chat/citations/targets";
import { findStatementReferenceMatches } from "@/sections/chat/citations/statement-reference-matcher";
import { logStatementNameResolutionFallback } from "@/lib/frontend-logger";

export type AnnotatedCitationMarkdown = {
  markdown: string;
};

export type CitationAnnotationOptions = {
  currentStatementDocumentId?: string | null;
};

export type CitationMarkdownProjectionAnnotation = {
  annotation: AnnotatedCitationMarkdown;
  explicitChunkTargetIds: string[];
};

function markerMarkdown(target: CitationTarget, index: number): string {
  return `[${index + 1}](citation:${encodeURIComponent(target.id)})`;
}

function sourceTokenRegex(): RegExp {
  return /\[(?:source|citation):([^\]]+)\]/gi;
}

type ProtectedSegment = {
  text: string;
  protected: boolean;
};

type ProtectedSpan = {
  start: number;
  end: number;
};

function isEscaped(text: string, index: number): boolean {
  let slashCount = 0;
  for (
    let cursor = index - 1;
    cursor >= 0 && text[cursor] === "\\";
    cursor -= 1
  ) {
    slashCount += 1;
  }
  return slashCount % 2 === 1;
}

function findBalancedClose(
  text: string,
  start: number,
  open: string,
  close: string,
): number {
  let depth = 0;
  for (let cursor = start; cursor < text.length; cursor += 1) {
    if (isEscaped(text, cursor)) continue;
    const char = text[cursor];
    if (char === open) {
      depth += 1;
    } else if (char === close) {
      depth -= 1;
      if (depth === 0) return cursor;
    }
  }
  return -1;
}

function markdownLinkEnd(text: string, start: number): number | null {
  const bracketStart = text.startsWith("![", start)
    ? start + 1
    : text[start] === "["
      ? start
      : -1;
  if (bracketStart < 0) return null;

  const closeBracket = findBalancedClose(text, bracketStart, "[", "]");
  if (closeBracket < 0) return null;

  const next = closeBracket + 1;
  if (text[next] === "(") {
    const closeParen = findBalancedClose(text, next, "(", ")");
    return closeParen >= 0 ? closeParen + 1 : text.length;
  }
  if (text[next] === "[") {
    const closeReference = findBalancedClose(text, next, "[", "]");
    return closeReference >= 0 ? closeReference + 1 : text.length;
  }
  return null;
}

function codeOrMathSpanEnd(text: string, start: number): number | null {
  const marker = text.startsWith("```", start)
    ? "```"
    : text.startsWith("~~~", start)
      ? "~~~"
      : text.startsWith("$$", start)
        ? "$$"
        : text[start] === "`" || text[start] === "$"
          ? text[start]
          : null;
  if (!marker) return null;
  const end = text.indexOf(marker, start + marker.length);
  return end >= 0 ? end + marker.length : text.length;
}

function nextProtectedSpan(text: string, start: number): ProtectedSpan | null {
  for (let cursor = start; cursor < text.length; cursor += 1) {
    if (isEscaped(text, cursor)) continue;

    const linkEnd = markdownLinkEnd(text, cursor);
    if (linkEnd !== null) {
      return { start: cursor, end: linkEnd };
    }

    const codeOrMathEnd = codeOrMathSpanEnd(text, cursor);
    if (codeOrMathEnd !== null) {
      return { start: cursor, end: codeOrMathEnd };
    }
  }
  return null;
}

function splitProtectedMarkdown(text: string): ProtectedSegment[] {
  const segments: ProtectedSegment[] = [];
  let cursor = 0;
  while (cursor < text.length) {
    const span = nextProtectedSpan(text, cursor);
    if (!span) {
      segments.push({ text: text.slice(cursor), protected: false });
      break;
    }
    if (span.start > cursor) {
      segments.push({ text: text.slice(cursor, span.start), protected: false });
    }
    segments.push({ text: text.slice(span.start, span.end), protected: true });
    cursor = span.end;
  }
  return segments;
}

function replaceSourceTokens(
  text: string,
  citationIndex: CitationIndex,
): { text: string; citedTargets: CitationTarget[]; changed: boolean } {
  const citedTargets: CitationTarget[] = [];
  let changed = false;
  const output = text.replace(sourceTokenRegex(), (token, rawIds: string) => {
    const sourceRefs = rawIds
      .split(",")
      .map((item) => item.trim())
      .filter(Boolean);
    if (!sourceRefs.length) return token;

    const resolvedTargets: { target: CitationTarget; index: number }[] = [];
    for (const sourceRef of sourceRefs) {
      const target = citationIndex.resolveSourceRef(sourceRef);
      if (!target) return token;
      const index = citationIndex.targetIndex(target.id);
      if (index === undefined) return token;
      resolvedTargets.push({ target, index });
    }

    const renderedTokens = resolvedTargets.map(({ target, index }) => {
      citedTargets.push(target);
      return sourceTokenMarkdown(target, index, citationIndex.documentLabels);
    });

    changed = true;
    return renderedTokens.join(", ");
  });
  return { text: output, citedTargets, changed };
}

function annotateStatementNames(
  text: string,
  citationIndex: CitationIndex,
  alreadyCited: Set<string>,
  currentStatementDocumentId?: string | null,
): { text: string; citedIds: string[] } {
  if (!currentStatementDocumentId) return { text, citedIds: [] };
  const statements = citationIndex.targets.filter(
    (target): target is StatementCitationTarget =>
      target.kind === "statement" &&
      target.documentId === currentStatementDocumentId &&
      !alreadyCited.has(target.id),
  );
  const insertions = findStatementReferenceMatches(text, statements).flatMap(
    (match) => {
      if (
        [
          "type_typo",
          "unique_label_fallback",
          "parent_label_fallback",
          "duplicate_fallback",
        ].includes(match.resolution.method)
      ) {
        logStatementNameResolutionFallback({
          target_id: match.target.id,
          statement_index: match.target.statementIndex,
          method: match.resolution.method,
          label_normalization_tier: match.resolution.labelNormalizationTier,
          type_edit_distance: match.resolution.typeEditDistance,
          ambiguous: match.resolution.ambiguous,
        });
      }
      const targetIndex = citationIndex.targetIndex(match.target.id);
      return targetIndex === undefined
        ? []
        : [
            {
              index: match.end,
              markdown: markerMarkdown(match.target, targetIndex),
              targetId: match.target.id,
            },
          ];
    },
  );

  if (!insertions.length) return { text, citedIds: [] };

  insertions.sort((left, right) => left.index - right.index);
  const output: string[] = [];
  let cursor = 0;
  for (const insertion of insertions) {
    output.push(text.slice(cursor, insertion.index), ` ${insertion.markdown}`);
    cursor = insertion.index;
  }
  output.push(text.slice(cursor));
  return {
    text: output.join(""),
    citedIds: insertions.map((item) => item.targetId),
  };
}

export function annotateMarkdownWithCitationIndexForProjection(
  markdown: string,
  citationIndex: CitationIndex,
  options: CitationAnnotationOptions = {},
): CitationMarkdownProjectionAnnotation {
  if (!citationIndex.targets.length || !markdown) {
    return { annotation: { markdown }, explicitChunkTargetIds: [] };
  }

  const explicitChunkIds: string[] = [];
  const cited = new Set<string>();

  const rendered = splitProtectedMarkdown(markdown).map((segment) => {
    if (segment.protected) return segment.text;
    const sourceResult = replaceSourceTokens(segment.text, citationIndex);
    sourceResult.citedTargets.forEach((target) => {
      cited.add(target.id);
      if (target.kind === "chunk") {
        explicitChunkIds.push(target.id);
      }
    });

    const statementResult = annotateStatementNames(
      sourceResult.text,
      citationIndex,
      cited,
      options.currentStatementDocumentId,
    );
    statementResult.citedIds.forEach((id) => {
      cited.add(id);
    });
    return statementResult.text;
  });

  return {
    annotation: { markdown: rendered.join("") },
    explicitChunkTargetIds: Array.from(new Set(explicitChunkIds)),
  };
}
