import type { StatementMentionOccurrence } from "@/lib/chat/types";
import { CitationIndex } from "@/sections/chat/citations/citation-index";
import { sourceTokenMarkdown } from "@/sections/chat/citations/labels";
import type { CitationTarget } from "@/sections/chat/citations/targets";

export type AnnotatedCitationMarkdown = {
  markdown: string;
};

export type CitationAnnotationOptions = {
  currentStatementDocumentId?: string | null;
  excludedStatementTargetIds?: ReadonlySet<string>;
  statementMentions?: readonly StatementMentionOccurrence[];
};

export type CitationMarkdownProjectionAnnotation = {
  annotation: AnnotatedCitationMarkdown;
  automaticStatementTargetIds: string[];
  explicitChunkTargetIds: string[];
};

type ProtectedSpan = Readonly<{
  start: number;
  end: number;
}>;

type TextOperation = Readonly<{
  start: number;
  end: number;
  markdown: string;
  sequence: number;
}>;

function markerMarkdown(target: CitationTarget, index: number): string {
  return `[${index + 1}](citation:${encodeURIComponent(target.id)})`;
}

function sourceTokenRegex(): RegExp {
  return /\[(?:source|citation):([^\]]+)\]/gi;
}

function bareExternalSourceRefRegex(): RegExp {
  return /\[(ext(?:_|\\_)\d{3,})\]/g;
}

function externalSourceRefDefinitionRegex(): RegExp {
  return /^((?: {0,3}>[ \t]?)* {0,3}(?:(?:[-+*]|\d{1,9}[.)])[ \t]{1,4})?)\[(ext(?:_|\\_)\d{3,})\]:/gm;
}

function normalizedExternalSourceRef(sourceRef: string): string {
  return sourceRef.replace("\\_", "_");
}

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
    // Consecutive explicit citations are not a Markdown [label][reference].
    // Keep image references and labels containing nested markers protected.
    if (
      closeReference >= 0 &&
      /^(?:\[(?:source|citation):[^\[\]]+\]){2}$/i.test(
        text.slice(start, closeReference + 1),
      )
    ) {
      return null;
    }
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

function protectedMarkdownSpans(text: string): ProtectedSpan[] {
  const spans: ProtectedSpan[] = [];
  let cursor = 0;
  while (cursor < text.length) {
    let next: ProtectedSpan | null = null;
    for (; cursor < text.length; cursor += 1) {
      if (isEscaped(text, cursor)) continue;
      const end =
        markdownLinkEnd(text, cursor) ?? codeOrMathSpanEnd(text, cursor);
      if (end !== null) {
        next = { start: cursor, end };
        break;
      }
    }
    if (!next) break;
    spans.push(next);
    cursor = next.end;
  }
  return spans;
}

function externalShortcutReferenceSpans(
  text: string,
  protectedSpans: readonly ProtectedSpan[],
): ProtectedSpan[] {
  const definedSourceRefs = new Set<string>();
  const spans: ProtectedSpan[] = [];
  const definitions = externalSourceRefDefinitionRegex();
  let match: RegExpExecArray | null;
  while ((match = definitions.exec(text)) !== null) {
    const start = match.index + (match[1]?.length ?? 0);
    const end = start + `[${match[2]}]`.length;
    if (protectedSpans.some((span) => overlaps(start, end, span))) continue;

    definedSourceRefs.add(normalizedExternalSourceRef(match[2] ?? ""));
    spans.push({ start, end });
  }
  if (!definedSourceRefs.size) return spans;

  const shortcuts = bareExternalSourceRefRegex();
  while ((match = shortcuts.exec(text)) !== null) {
    const start = match.index;
    const end = start + match[0].length;
    if (
      isEscaped(text, start) ||
      protectedSpans.some((span) => overlaps(start, end, span)) ||
      spans.some((span) => overlaps(start, end, span)) ||
      !definedSourceRefs.has(normalizedExternalSourceRef(match[1] ?? ""))
    ) {
      continue;
    }
    spans.push({ start, end });
  }
  return spans;
}

function overlaps(start: number, end: number, span: ProtectedSpan): boolean {
  return start < span.end && end > span.start;
}

function explicitSourceOperations(
  text: string,
  citationIndex: CitationIndex,
  protectedSpans: readonly ProtectedSpan[],
): {
  operations: TextOperation[];
  citedTargetIds: Set<string>;
  explicitChunkTargetIds: string[];
} {
  const operations: TextOperation[] = [];
  const citedTargetIds = new Set<string>();
  const explicitChunkTargetIds: string[] = [];
  const pattern = sourceTokenRegex();
  let match: RegExpExecArray | null;
  while ((match = pattern.exec(text)) !== null) {
    const start = match.index;
    const end = start + match[0].length;
    if (protectedSpans.some((span) => overlaps(start, end, span))) continue;

    const sourceRefs = (match[1] ?? "")
      .split(",")
      .map((item) => item.trim())
      .filter(Boolean);
    if (!sourceRefs.length) continue;

    const resolved = sourceRefs.flatMap((sourceRef) => {
      const target = citationIndex.resolveSourceRef(sourceRef);
      const index = target ? citationIndex.targetIndex(target.id) : undefined;
      return target && index !== undefined ? [{ target, index }] : [];
    });
    if (resolved.length !== sourceRefs.length) continue;

    for (const { target } of resolved) {
      citedTargetIds.add(target.id);
      if (target.kind === "chunk") explicitChunkTargetIds.push(target.id);
    }
    operations.push({
      start,
      end,
      markdown: resolved
        .map(({ target, index }) =>
          sourceTokenMarkdown(target, index, citationIndex.documentLabels),
        )
        .join(", "),
      sequence: operations.length,
    });
  }
  return { operations, citedTargetIds, explicitChunkTargetIds };
}

function bareExternalSourceOperations(
  text: string,
  citationIndex: CitationIndex,
  protectedSpans: readonly ProtectedSpan[],
  claimedOperations: readonly TextOperation[],
): TextOperation[] {
  const operations: TextOperation[] = [];
  const pattern = bareExternalSourceRefRegex();
  let match: RegExpExecArray | null;
  while ((match = pattern.exec(text)) !== null) {
    const start = match.index;
    const end = start + match[0].length;
    if (
      isEscaped(text, start) ||
      protectedSpans.some((span) => overlaps(start, end, span)) ||
      claimedOperations.some((operation) => overlaps(start, end, operation))
    ) {
      continue;
    }

    const sourceRef = normalizedExternalSourceRef(match[1] ?? "");
    const target = citationIndex.uniqueSourceRefTarget(sourceRef ?? null);
    const index = target ? citationIndex.targetIndex(target.id) : undefined;
    if (target?.kind !== "external-source" || index === undefined) continue;

    operations.push({
      start,
      end,
      markdown: sourceTokenMarkdown(
        target,
        index,
        citationIndex.documentLabels,
      ),
      sequence: operations.length,
    });
  }
  return operations;
}

function assertValidMentionSpans(
  text: string,
  mentions: readonly StatementMentionOccurrence[],
): void {
  const identities = new Set<string>();
  for (const mention of mentions) {
    if (mention.end_utf16 <= mention.start_utf16) {
      throw new Error("Statement mention span must be non-empty");
    }
    if (
      mention.overlap_group !== null &&
      mention.overlap_group.trim().length === 0
    ) {
      throw new Error(
        "Expected a non-empty string for statement overlap group",
      );
    }
    if (
      !Number.isSafeInteger(mention.start_utf16) ||
      !Number.isSafeInteger(mention.end_utf16) ||
      mention.start_utf16 < 0 ||
      mention.end_utf16 > text.length
    ) {
      throw new Error("Invalid statement mention UTF-16 bounds");
    }
    const identity = `${mention.start_utf16}:${mention.end_utf16}:${mention.statement_index}`;
    if (identities.has(identity)) {
      throw new Error("Duplicate statement mention occurrence");
    }
    identities.add(identity);
  }
}

function statementMentionOperations(
  text: string,
  citationIndex: CitationIndex,
  mentions: readonly StatementMentionOccurrence[],
  documentId: string | null | undefined,
  protectedSpans: readonly ProtectedSpan[],
  explicitOperations: readonly TextOperation[],
  citedTargetIds: ReadonlySet<string>,
  excludedTargetIds: ReadonlySet<string>,
): { operations: TextOperation[]; citedTargetIds: string[] } {
  if (!mentions.length) return { operations: [], citedTargetIds: [] };
  if (!documentId) {
    throw new Error("Statement mention annotations require a current document");
  }
  assertValidMentionSpans(text, mentions);

  const occupied: Array<ProtectedSpan & { overlapGroup: string | null }> = [];
  const selectedTargetIds = new Set([...citedTargetIds, ...excludedTargetIds]);
  const newlyCitedTargetIds: string[] = [];
  const operations: TextOperation[] = [];
  const ordered = mentions.toSorted(
    (left, right) =>
      left.start_utf16 - right.start_utf16 ||
      right.end_utf16 - left.end_utf16 ||
      left.statement_index - right.statement_index,
  );
  for (const mention of ordered) {
    const start = mention.start_utf16;
    const end = mention.end_utf16;
    const targetId = `${documentId}:statement:${mention.statement_index}`;
    if (selectedTargetIds.has(targetId)) continue;
    if (
      protectedSpans.some((span) => overlaps(start, end, span)) ||
      explicitOperations.some((operation) => overlaps(start, end, operation))
    ) {
      continue;
    }
    if (
      occupied.some(
        (span) =>
          overlaps(start, end, span) &&
          !(
            mention.overlap_group && mention.overlap_group === span.overlapGroup
          ),
      )
    ) {
      continue;
    }

    const target = citationIndex.targetById(targetId);
    const targetIndex = citationIndex.targetIndex(targetId);
    if (
      !target ||
      target.kind !== "statement" ||
      target.documentId !== documentId ||
      target.statementIndex !== mention.statement_index ||
      targetIndex === undefined
    ) {
      throw new Error(
        "Statement mention target is missing from citation index",
      );
    }
    occupied.push({ start, end, overlapGroup: mention.overlap_group });
    selectedTargetIds.add(targetId);
    newlyCitedTargetIds.push(targetId);
    operations.push({
      start: end,
      end,
      markdown: ` ${markerMarkdown(target, targetIndex)}`,
      sequence: operations.length,
    });
  }
  return { operations, citedTargetIds: newlyCitedTargetIds };
}

function applyTextOperations(
  text: string,
  operations: readonly TextOperation[],
): string {
  if (!operations.length) return text;
  const ordered = operations.toSorted(
    (left, right) =>
      left.start - right.start ||
      left.end - right.end ||
      left.sequence - right.sequence,
  );
  const output: string[] = [];
  let cursor = 0;
  for (const operation of ordered) {
    if (operation.start < cursor) {
      throw new Error("Citation text operations overlap");
    }
    output.push(text.slice(cursor, operation.start), operation.markdown);
    cursor = operation.end;
  }
  output.push(text.slice(cursor));
  return output.join("");
}

export function annotateMarkdownWithCitationIndexForProjection(
  markdown: string,
  citationIndex: CitationIndex,
  options: CitationAnnotationOptions = {},
): CitationMarkdownProjectionAnnotation {
  if (!markdown) {
    return {
      annotation: { markdown },
      automaticStatementTargetIds: [],
      explicitChunkTargetIds: [],
    };
  }

  const markdownProtectedSpans = protectedMarkdownSpans(markdown);
  const protectedSpans = [
    ...markdownProtectedSpans,
    ...externalShortcutReferenceSpans(markdown, markdownProtectedSpans),
  ];
  const explicit = explicitSourceOperations(
    markdown,
    citationIndex,
    markdownProtectedSpans,
  );
  const citationOperations = [
    ...explicit.operations,
    ...bareExternalSourceOperations(
      markdown,
      citationIndex,
      protectedSpans,
      explicit.operations,
    ),
  ].map((operation, sequence) => ({ ...operation, sequence }));
  const statementOperations = statementMentionOperations(
    markdown,
    citationIndex,
    options.statementMentions ?? [],
    options.currentStatementDocumentId,
    protectedSpans,
    citationOperations,
    explicit.citedTargetIds,
    options.excludedStatementTargetIds ?? new Set<string>(),
  );

  return {
    annotation: {
      markdown: applyTextOperations(markdown, [
        ...citationOperations,
        ...statementOperations.operations,
      ]),
    },
    automaticStatementTargetIds: statementOperations.citedTargetIds,
    explicitChunkTargetIds: Array.from(
      new Set(explicit.explicitChunkTargetIds),
    ),
  };
}

export function explicitCitationTargetIds(
  markdown: string,
  citationIndex: CitationIndex,
): ReadonlySet<string> {
  return explicitSourceOperations(
    markdown,
    citationIndex,
    protectedMarkdownSpans(markdown),
  ).citedTargetIds;
}
