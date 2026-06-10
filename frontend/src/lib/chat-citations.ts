import { defaultUrlTransform } from "react-markdown";
import { preferRegions, type RegionGeometry } from "@/lib/pdf-highlights";
import { findStatementReferenceMatches } from "@/lib/statement-reference-matcher";
import type { DocumentStatementDetailRead } from "@/lib/backend-api";

export type CitationTarget = {
  id: string;
  kind: "chunk" | "statement";
  label: string;
  documentId: string;
  documentRef?: string;
  documentTitle?: string;
  chunkId?: string;
  sourceRef?: string;
  statementIndex?: number;
  name?: string;
  statementType?: string | null;
  authorLabel?: string | null;
  systemNumber?: string | null;
  aliases?: string[];
  pageIndices: number[];
  markdownStartLine?: number | null;
  markdownEndLine?: number | null;
  regions: RegionGeometry[];
  snippet?: string | null;
};

export type AnnotatedCitationMarkdown = {
  markdown: string;
  inlineTargetIds: string[];
  explicitChunkTargetIds: string[];
};

export type FallbackSourceRow = {
  label: "Sources" | "Other sources";
  targets: CitationTarget[];
};

type ToolOutputPart = {
  type?: unknown;
  state?: unknown;
  output?: unknown;
};

type CitationMessageLike = {
  role?: unknown;
  metadata?: {
    citation_context?: {
      current_pdf_document_id?: string | null;
    } | null;
  } | null;
};

const CITATION_DOCUMENT_ID_SEPARATOR = "\n";

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function stringValue(value: unknown): string | undefined {
  return typeof value === "string" && value.trim() ? value.trim() : undefined;
}

function numberValue(value: unknown): number | undefined {
  return Number.isInteger(value) ? (value as number) : undefined;
}

function pageIndices(value: unknown): number[] {
  return Array.isArray(value)
    ? value.filter((item): item is number => Number.isInteger(item))
    : [];
}

function snippetValue(value: unknown): string | null {
  return typeof value === "string" && value.trim() ? value.trim() : null;
}

function aliasesValue(value: unknown): string[] {
  return Array.isArray(value)
    ? value.filter(
        (item): item is string => typeof item === "string" && !!item.trim(),
      )
    : [];
}

function uniqueTargets(targets: CitationTarget[]): CitationTarget[] {
  const seen = new Set<string>();
  const output: CitationTarget[] = [];
  for (const target of targets) {
    if (seen.has(target.id)) continue;
    seen.add(target.id);
    output.push(target);
  }
  return output;
}

function chunkTarget(payload: Record<string, unknown>): CitationTarget | null {
  const documentId = stringValue(payload.document_id);
  const chunkId = stringValue(payload.chunk_id);
  if (!documentId || !chunkId) return null;
  const pages = pageIndices(payload.page_indices);
  const regions = preferRegions(payload);
  if (!pages.length && !regions.length) return null;
  const documentRef = stringValue(payload.document_ref);
  const sourceRef = stringValue(payload.source_ref);

  return {
    id: `${documentId}:chunk:${chunkId}`,
    kind: "chunk",
    label: chunkId,
    documentId,
    ...(documentRef ? { documentRef } : {}),
    documentTitle: stringValue(payload.document_title),
    chunkId,
    ...(sourceRef ? { sourceRef } : {}),
    pageIndices: pages,
    markdownStartLine: numberValue(payload.markdown_start_line) ?? null,
    markdownEndLine: numberValue(payload.markdown_end_line) ?? null,
    regions,
    snippet: snippetValue(payload.snippet) ?? snippetValue(payload.text),
  };
}

function ragSourceTarget(
  payload: Record<string, unknown>,
): CitationTarget | null {
  const documentId = stringValue(payload.documentId);
  const chunkId = stringValue(payload.chunkId);
  if (!documentId || !chunkId) return null;
  const pages = pageIndices(payload.pageIndices);
  const regions = preferRegions(payload);
  if (!pages.length && !regions.length) return null;
  const documentRef = stringValue(payload.documentRef);
  const sourceRef = stringValue(payload.sourceRef);

  return {
    id:
      stringValue(payload.sourceId) ??
      stringValue(payload.citationId) ??
      `${documentId}:chunk:${chunkId}`,
    kind: "chunk",
    label: chunkId,
    documentId,
    ...(documentRef ? { documentRef } : {}),
    documentTitle:
      stringValue(payload.documentTitle) ?? stringValue(payload.title),
    chunkId,
    ...(sourceRef ? { sourceRef } : {}),
    pageIndices: pages,
    markdownStartLine: numberValue(payload.markdownStartLine) ?? null,
    markdownEndLine: numberValue(payload.markdownEndLine) ?? null,
    regions,
    snippet: snippetValue(payload.snippet),
  };
}

function statementTarget(
  statement: Record<string, unknown>,
  fallbackDocumentId?: string,
  fallbackDocumentTitle?: string,
  options: { requireLocation?: boolean } = {},
): CitationTarget | null {
  const documentId =
    stringValue(statement.document_id) ?? stringValue(fallbackDocumentId);
  const statementIndex = numberValue(statement.statement_index);
  if (!documentId || statementIndex === undefined) return null;

  const regions = preferRegions(statement);
  const pages = pageIndices(statement.page_indices);
  if (options.requireLocation !== false && !regions.length && !pages.length) {
    return null;
  }

  const name = stringValue(statement.name);

  return {
    id: `${documentId}:statement:${statementIndex}`,
    kind: "statement",
    label: name ?? "Statement",
    documentId,
    documentTitle:
      stringValue(statement.document_title) ??
      stringValue(fallbackDocumentTitle),
    statementIndex,
    name,
    statementType: stringValue(statement.statement_type) ?? null,
    authorLabel: stringValue(statement.author_label) ?? null,
    systemNumber: stringValue(statement.system_number) ?? null,
    aliases: aliasesValue(statement.aliases),
    pageIndices: pages,
    markdownStartLine: numberValue(statement.markdown_start_line) ?? null,
    markdownEndLine: numberValue(statement.markdown_end_line) ?? null,
    regions,
    snippet: snippetValue(statement.snippet),
  };
}

export function extractCitationTargetsFromToolPayload(
  payload: unknown,
): CitationTarget[] {
  if (Array.isArray(payload)) {
    return uniqueTargets(
      payload.flatMap((item) => extractCitationTargetsFromToolPayload(item)),
    );
  }
  if (!isObject(payload)) return [];

  const targets: CitationTarget[] = [];
  const directChunk = chunkTarget(payload);
  if (directChunk) targets.push(directChunk);

  const documentId = stringValue(payload.document_id);
  const documentTitle = stringValue(payload.document_title);
  const statements = payload.statements;
  if (Array.isArray(statements)) {
    for (const statement of statements) {
      if (!isObject(statement)) continue;
      const target = statementTarget(statement, documentId, documentTitle);
      if (target) targets.push(target);
    }
  }

  const chunks = payload.chunks;
  if (Array.isArray(chunks)) {
    for (const chunk of chunks) {
      if (!isObject(chunk)) continue;
      targets.push(...extractCitationTargetsFromToolPayload(chunk));
    }
  }

  return uniqueTargets(targets);
}

export function citationTargetsFromMessageParts(
  parts: unknown[],
): CitationTarget[] {
  const ragSourceTargets: CitationTarget[] = [];
  let hasRagSourcesPart = false;
  for (const part of parts) {
    if (!isObject(part)) continue;
    if (part.type === "data-rag-sources") {
      hasRagSourcesPart = true;
      const data = part.data;
      if (!isObject(data) || !Array.isArray(data.sources)) continue;
      for (const source of data.sources) {
        if (!isObject(source)) continue;
        const target = ragSourceTarget(source);
        if (target) ragSourceTargets.push(target);
      }
    }
  }
  if (hasRagSourcesPart) {
    return uniqueTargets(ragSourceTargets);
  }

  const targets: CitationTarget[] = [];
  for (const part of parts) {
    if (!isObject(part)) continue;
    const toolPart = part as ToolOutputPart;
    if (
      toolPart.state === "output-available" &&
      toolPart.type === "tool-retrieve_project_context"
    ) {
      targets.push(...extractCitationTargetsFromToolPayload(toolPart.output));
    }
  }
  return uniqueTargets(targets);
}

function markerMarkdown(target: CitationTarget, index: number): string {
  return `[${index + 1}](citation:${encodeURIComponent(target.id)})`;
}

function escapedMarkdownLinkLabel(label: string): string {
  return label.replace(/([\\[\]])/g, "\\$1");
}

type DocumentDisplayLabel = {
  label: string;
  ordinal: string;
  title?: string;
  hasDuplicateTitle: boolean;
};

function documentDisplayLabels(
  targets: CitationTarget[],
): Map<string, DocumentDisplayLabel> {
  const titlesByDocument = new Map<string, string | undefined>();
  const ordinalsByDocument = new Map<string, string>();

  for (const target of targets) {
    const title = target.documentTitle?.trim() || undefined;
    if (!ordinalsByDocument.has(target.documentId)) {
      ordinalsByDocument.set(
        target.documentId,
        `D${ordinalsByDocument.size + 1}`,
      );
      titlesByDocument.set(target.documentId, title);
    } else if (title && !titlesByDocument.get(target.documentId)) {
      titlesByDocument.set(target.documentId, title);
    }
  }

  const titleCounts = new Map<string, number>();
  for (const title of titlesByDocument.values()) {
    if (!title) continue;
    titleCounts.set(title, (titleCounts.get(title) ?? 0) + 1);
  }

  const labels = new Map<string, DocumentDisplayLabel>();
  for (const [documentId, ordinal] of ordinalsByDocument) {
    const title = titlesByDocument.get(documentId);
    const hasDuplicateTitle = !!title && (titleCounts.get(title) ?? 0) > 1;
    labels.set(documentId, {
      label: title
        ? hasDuplicateTitle
          ? `${title} (${ordinal})`
          : title
        : ordinal,
      ordinal,
      title,
      hasDuplicateTitle,
    });
  }
  return labels;
}

function chunkSourceDescriptor(
  target: CitationTarget,
  fallbackIndex: number,
): string {
  const label = sourceRowTargetLabel(target, fallbackIndex);
  return /^\d+$/.test(label) ? `chunk ${label}` : label;
}

function sourceTokenLabelWithDocumentLabel(
  target: CitationTarget,
  fallbackIndex: number,
  documentLabel?: DocumentDisplayLabel,
): string {
  const displayLabel =
    documentLabel?.label ?? target.documentTitle?.trim() ?? target.documentId;
  if (target.kind === "statement") {
    return `${displayLabel}: ${target.name ?? target.label}`;
  }
  const descriptor = chunkSourceDescriptor(target, fallbackIndex);
  if (documentLabel?.title && documentLabel.hasDuplicateTitle) {
    return `${documentLabel.title} (${documentLabel.ordinal}, ${descriptor})`;
  }
  return `${displayLabel} (${descriptor})`;
}

function sourceTokenMarkdown(
  target: CitationTarget,
  index: number,
  documentLabels: Map<string, DocumentDisplayLabel>,
): string {
  const label = escapedMarkdownLinkLabel(
    sourceTokenLabelWithDocumentLabel(
      target,
      index + 1,
      documentLabels.get(target.documentId),
    ),
  );
  return `[${label}](citation:${encodeURIComponent(target.id)})`;
}

export function citationUrlTransform(url: string, key: string): string {
  if (key === "href" && url.startsWith("citation:")) {
    return url;
  }
  return defaultUrlTransform(url);
}

function sourceTokenRegex(): RegExp {
  return /\[(?:source|citation):([^\]]+)\]/gi;
}

export function citationDocumentIdsFromMessages(
  messages: CitationMessageLike[],
): string[] {
  return Array.from(
    new Set(
      messages.flatMap((message) => {
        if (message.role !== "assistant") return [];
        const documentId =
          message.metadata?.citation_context?.current_pdf_document_id?.trim();
        return documentId ? [documentId] : [];
      }),
    ),
  ).sort();
}

export function citationDocumentIdsKey(documentIds: string[]): string {
  return documentIds.join(CITATION_DOCUMENT_ID_SEPARATOR);
}

export function citationDocumentIdsFromKey(key: string): string[] {
  return key ? key.split(CITATION_DOCUMENT_ID_SEPARATOR) : [];
}

export function nextCitationDocumentIdsToLoad(
  documentIds: string[],
  loadedDocumentIds: ReadonlySet<string>,
  inFlightDocumentIds: ReadonlySet<string>,
): string[] {
  return documentIds.filter(
    (documentId) =>
      !loadedDocumentIds.has(documentId) &&
      !inFlightDocumentIds.has(documentId),
  );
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
  targets: CitationTarget[],
  targetIndexes: Map<string, number>,
): { text: string; citedTargets: CitationTarget[]; changed: boolean } {
  const documentLabels = documentDisplayLabels(targets);
  const targetsById = new Map(targets.map((target) => [target.id, target]));
  const chunkTargets = targets.filter((target) => target.kind === "chunk");
  const targetsBySourceRef = new Map<string, CitationTarget[]>();
  const chunksByChunkId = new Map<string, CitationTarget[]>();
  for (const target of chunkTargets) {
    if (target.sourceRef) {
      const existing = targetsBySourceRef.get(target.sourceRef) ?? [];
      existing.push(target);
      targetsBySourceRef.set(target.sourceRef, existing);
    }
    if (!target.chunkId) continue;
    const existing = chunksByChunkId.get(target.chunkId) ?? [];
    existing.push(target);
    chunksByChunkId.set(target.chunkId, existing);
  }
  const citedTargets: CitationTarget[] = [];
  let changed = false;
  const uniqueSourceRefTarget = (
    sourceRef: string | null,
  ): CitationTarget | null => {
    if (!sourceRef) return null;
    const matches = targetsBySourceRef.get(sourceRef) ?? [];
    return matches.length === 1 ? matches[0] : null;
  };
  const uniqueChunkTarget = (chunkId: string | null): CitationTarget | null => {
    if (!chunkId) return null;
    const matches = chunksByChunkId.get(chunkId) ?? [];
    return matches.length === 1 ? matches[0] : null;
  };
  const resolveSourceRef = (rawId: string): CitationTarget | null => {
    const exactTarget = targetsById.get(rawId);
    return (
      exactTarget ??
      uniqueSourceRefTarget(rawId) ??
      uniqueChunkTarget(rawId) ??
      null
    );
  };
  const output = text.replace(sourceTokenRegex(), (token, rawIds: string) => {
    const sourceRefs = rawIds
      .split(",")
      .map((item) => item.trim())
      .filter(Boolean);
    if (!sourceRefs.length) return token;

    const resolvedTargets: { target: CitationTarget; index: number }[] = [];
    for (const sourceRef of sourceRefs) {
      const target = resolveSourceRef(sourceRef);
      if (!target) return token;
      const index = targetIndexes.get(target.id);
      if (index === undefined) return token;
      resolvedTargets.push({ target, index });
    }

    const renderedTokens = resolvedTargets.map(({ target, index }) => {
      citedTargets.push(target);
      return sourceTokenMarkdown(target, index, documentLabels);
    });

    changed = true;
    return renderedTokens.join(", ");
  });
  return { text: output, citedTargets, changed };
}

function annotateStatementNames(
  text: string,
  targets: CitationTarget[],
  targetIndexes: Map<string, number>,
  alreadyCited: Set<string>,
  currentStatementDocumentId?: string | null,
): { text: string; citedIds: string[] } {
  if (!currentStatementDocumentId) return { text, citedIds: [] };
  const statements = targets.filter(
    (target) =>
      target.kind === "statement" &&
      target.documentId === currentStatementDocumentId &&
      !alreadyCited.has(target.id),
  );
  const insertions = findStatementReferenceMatches(text, statements).flatMap(
    (match) => {
      const targetIndex = targetIndexes.get(match.target.id);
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

  insertions.sort((left, right) => right.index - left.index);
  let output = text;
  for (const insertion of insertions) {
    output = `${output.slice(0, insertion.index)} ${insertion.markdown}${output.slice(
      insertion.index,
    )}`;
  }
  return {
    text: output,
    citedIds: insertions.map((item) => item.targetId),
  };
}

export function annotateMarkdownWithCitations(
  markdown: string,
  targets: CitationTarget[],
  options: { currentStatementDocumentId?: string | null } = {},
): AnnotatedCitationMarkdown {
  if (!targets.length || !markdown) {
    return {
      markdown,
      inlineTargetIds: [],
      explicitChunkTargetIds: [],
    };
  }

  const targetIndexes = new Map(
    targets.map((target, index) => [target.id, index] as const),
  );
  const inlineIds: string[] = [];
  const explicitChunkIds: string[] = [];
  const cited = new Set<string>();

  const rendered = splitProtectedMarkdown(markdown).map((segment) => {
    if (segment.protected) return segment.text;
    const sourceResult = replaceSourceTokens(
      segment.text,
      targets,
      targetIndexes,
    );
    sourceResult.citedTargets.forEach((target) => {
      cited.add(target.id);
      inlineIds.push(target.id);
      if (target.kind === "chunk") {
        explicitChunkIds.push(target.id);
      }
    });

    const statementResult = annotateStatementNames(
      sourceResult.text,
      targets,
      targetIndexes,
      cited,
      options.currentStatementDocumentId,
    );
    statementResult.citedIds.forEach((id) => {
      cited.add(id);
      inlineIds.push(id);
    });
    return statementResult.text;
  });

  return {
    markdown: rendered.join(""),
    inlineTargetIds: inlineIds,
    explicitChunkTargetIds: Array.from(new Set(explicitChunkIds)),
  };
}

export function chunkCitationTargets(
  targets: CitationTarget[],
): CitationTarget[] {
  return targets.filter((target) => target.kind === "chunk");
}

export function fallbackSourceRow(
  targets: CitationTarget[],
  annotation: Pick<AnnotatedCitationMarkdown, "explicitChunkTargetIds">,
): FallbackSourceRow | null {
  const chunkTargets = chunkCitationTargets(targets);
  if (!chunkTargets.length) return null;

  const explicitChunkIds = new Set(annotation.explicitChunkTargetIds);
  if (!explicitChunkIds.size) {
    return { label: "Sources", targets: chunkTargets };
  }

  const remainingTargets = chunkTargets.filter(
    (target) => !explicitChunkIds.has(target.id),
  );
  return remainingTargets.length
    ? { label: "Other sources", targets: remainingTargets }
    : null;
}

export function sourceRowTargetLabel(
  target: CitationTarget,
  fallbackIndex: number,
): string {
  const chunkId = target.chunkId?.trim();
  const canonicalChunkNumber = chunkId?.match(/^chunk_(\d+)$/)?.[1];
  if (canonicalChunkNumber) {
    return canonicalChunkNumber.replace(/^0+/, "") || "0";
  }

  const label = target.label.trim();
  return label || String(fallbackIndex);
}

export function sourceRowTargetLabels(
  targets: CitationTarget[],
  fallbackIndexForTarget: (target: CitationTarget, index: number) => number,
): string[] {
  const baseLabels = targets.map((target, index) =>
    sourceRowTargetLabel(target, fallbackIndexForTarget(target, index)),
  );
  const labelCounts = new Map<string, number>();
  for (const label of baseLabels) {
    labelCounts.set(label, (labelCounts.get(label) ?? 0) + 1);
  }

  const documentLabels = documentDisplayLabels(targets);

  return baseLabels.map((label, index) =>
    (labelCounts.get(label) ?? 0) > 1
      ? `${
          documentLabels.get(targets[index].documentId)?.label ??
          targets[index].documentId
        }:${label}`
      : label,
  );
}

export function mergeCitationTargets(
  ...targetGroups: CitationTarget[][]
): CitationTarget[] {
  return uniqueTargets(targetGroups.flat());
}

export function citationTargetsFromStatementCatalog(
  payload: unknown,
): CitationTarget[] {
  if (!Array.isArray(payload)) return [];
  return uniqueTargets(
    payload.flatMap((item) => {
      if (!isObject(item)) return [];
      const target = statementTarget(item, undefined, undefined, {
        requireLocation: false,
      });
      return target ? [target] : [];
    }),
  );
}

export function citationTargetFromStatementDetail(
  statement: DocumentStatementDetailRead,
): CitationTarget {
  const statementRegions = preferRegions({
    line_regions: statement.line_regions,
    pdf_regions: statement.pdf_regions,
  });
  const proofRegions = preferRegions({
    line_regions: statement.proof_line_regions,
    pdf_regions: statement.proof_pdf_regions,
  });
  const statementPages = pageIndices(statement.page_indices);
  const proofPages = pageIndices(statement.proof_page_indices);
  const regions = statementRegions.length ? statementRegions : proofRegions;
  const pages = statementPages.length ? statementPages : proofPages;
  const name = stringValue(statement.name);

  return {
    id: `${statement.document_id}:statement:${statement.statement_index}`,
    kind: "statement",
    label: name ?? "Statement",
    documentId: statement.document_id,
    documentTitle: stringValue(statement.document_title),
    statementIndex: statement.statement_index,
    name,
    statementType: stringValue(statement.statement_type) ?? null,
    authorLabel: stringValue(statement.author_label) ?? null,
    systemNumber: stringValue(statement.system_number) ?? null,
    aliases: aliasesValue(statement.aliases),
    pageIndices: pages,
    markdownStartLine:
      numberValue(statement.markdown_start_line) ??
      numberValue(statement.proof_markdown_start_line) ??
      null,
    markdownEndLine:
      numberValue(statement.markdown_end_line) ??
      numberValue(statement.proof_markdown_end_line) ??
      null,
    regions,
    snippet: null,
  };
}
