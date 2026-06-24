import type { DocumentStatementDetailRead } from "@/lib/backend-api";
import {
  decodeLineRegions,
  decodePageIndices,
  decodePdfRegions,
  decodeRagSourcesData,
} from "@/lib/chat-citation-contracts";
import type {
  RagSourceData,
  RagSourcesData,
  StatementSearchSourceData,
} from "@/lib/chat-types";
import { preferRegions, type RegionGeometry } from "@/lib/pdf-highlights";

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

export interface CitationHighlightTarget {
  documentId: string;
  label: string;
  regions: RegionGeometry[];
  pageIndices: number[];
}

type CitationLocationPayload = {
  pageIndices: number[];
  lineRegions: RegionGeometry[];
  pdfRegions: RegionGeometry[];
  regions: RegionGeometry[];
};

export function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

export function stringValue(value: unknown): string | undefined {
  return typeof value === "string" && value.trim() ? value.trim() : undefined;
}

export function numberValue(value: unknown): number | undefined {
  return Number.isInteger(value) ? (value as number) : undefined;
}

export function citationPageIndices(value: unknown): number[] {
  return decodePageIndices(value) ?? [];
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

export function uniqueCitationTargets(
  targets: CitationTarget[],
): CitationTarget[] {
  const seen = new Set<string>();
  const output: CitationTarget[] = [];
  for (const target of targets) {
    if (seen.has(target.id)) continue;
    seen.add(target.id);
    output.push(target);
  }
  return output;
}

function optionalPageIndices(
  payload: Record<string, unknown>,
  key: string,
): number[] | null {
  return key in payload ? decodePageIndices(payload[key]) : [];
}

function optionalLineRegions(
  payload: Record<string, unknown>,
  key: string,
): RegionGeometry[] | null {
  return key in payload ? decodeLineRegions(payload[key]) : [];
}

function optionalPdfRegions(
  payload: Record<string, unknown>,
  key: string,
): RegionGeometry[] | null {
  return key in payload ? decodePdfRegions(payload[key]) : [];
}

function citationLocation(
  payload: Record<string, unknown>,
  keys: {
    pageIndices: string;
    lineRegions: string;
    pdfRegions: string;
  },
): CitationLocationPayload | null {
  const pageIndices = optionalPageIndices(payload, keys.pageIndices);
  const lineRegions = optionalLineRegions(payload, keys.lineRegions);
  const pdfRegions = optionalPdfRegions(payload, keys.pdfRegions);
  if (!pageIndices || !lineRegions || !pdfRegions) return null;

  return {
    pageIndices,
    lineRegions,
    pdfRegions,
    regions: preferRegions({
      line_regions: lineRegions,
      pdf_regions: pdfRegions,
    }),
  };
}

function ragSourceTarget(payload: RagSourceData): CitationTarget | null {
  const regions = preferRegions({
    line_regions: payload.line_regions,
    pdf_regions: payload.pdf_regions,
  });
  if (!payload.pageIndices.length && !regions.length) return null;
  return {
    id: payload.sourceId || payload.citationId,
    kind: "chunk",
    label: payload.chunkId,
    documentId: payload.documentId,
    ...(payload.documentRef ? { documentRef: payload.documentRef } : {}),
    documentTitle: payload.documentTitle || payload.title,
    chunkId: payload.chunkId,
    ...(payload.sourceRef ? { sourceRef: payload.sourceRef } : {}),
    pageIndices: payload.pageIndices,
    markdownStartLine: payload.markdownStartLine,
    markdownEndLine: payload.markdownEndLine,
    regions,
    snippet: payload.snippet,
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

  const location = citationLocation(statement, {
    pageIndices: "page_indices",
    lineRegions: "line_regions",
    pdfRegions: "pdf_regions",
  });
  if (!location) return null;
  if (
    options.requireLocation !== false &&
    !location.regions.length &&
    !location.pageIndices.length
  ) {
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
    pageIndices: location.pageIndices,
    markdownStartLine: numberValue(statement.markdown_start_line) ?? null,
    markdownEndLine: numberValue(statement.markdown_end_line) ?? null,
    regions: location.regions,
    snippet: snippetValue(statement.snippet),
  };
}

export function citationTargetsFromMessageParts(
  parts: unknown[],
): CitationTarget[] {
  const ragSourceTargets: CitationTarget[] = [];
  let hasRagSourcesPart = false;
  for (const part of parts) {
    const data = ragSourcesDataFromPart(part);
    if (!data) continue;
    hasRagSourcesPart = true;
    for (const source of data.sources) {
      const target = ragSourceTarget(source);
      if (target) ragSourceTargets.push(target);
    }
  }
  if (hasRagSourcesPart) {
    return uniqueCitationTargets(ragSourceTargets);
  }

  return [];
}

function ragSourcesDataFromPart(part: unknown): RagSourcesData | null {
  if (
    !isObject(part) ||
    part.type !== "data-rag-sources" ||
    !("data" in part)
  ) {
    return null;
  }
  return decodeRagSourcesData(part.data);
}

function uniquePageIndicesFromRegions(regions: RegionGeometry[]): number[] {
  const output: number[] = [];
  const seen = new Set<number>();
  for (const region of regions) {
    if (!Number.isInteger(region.page_index) || seen.has(region.page_index)) {
      continue;
    }
    seen.add(region.page_index);
    output.push(region.page_index);
  }
  return output;
}

export function pageIndicesForCitationTarget(target: CitationTarget): number[] {
  return target.pageIndices.length
    ? target.pageIndices
    : uniquePageIndicesFromRegions(target.regions);
}

export function citationHighlightTargetsFromStatementSearchSource(
  source: StatementSearchSourceData,
): CitationHighlightTarget[] {
  return source.targets.flatMap((target, index) => {
    const regions = preferRegions({
      line_regions: target.line_regions,
      pdf_regions: target.pdf_regions,
    });
    const pageIndices = target.page_indices.length
      ? target.page_indices
      : uniquePageIndicesFromRegions([
          ...target.line_regions,
          ...target.pdf_regions,
        ]);
    if (!regions.length && !pageIndices.length) return [];
    return [
      {
        documentId: source.document_id,
        label: target.label || `Highlight source ${index + 1}`,
        regions,
        pageIndices,
      },
    ];
  });
}

export function citationTargetsFromStatementCatalog(
  payload: unknown,
): CitationTarget[] {
  if (!Array.isArray(payload)) return [];
  return uniqueCitationTargets(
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
  const statementPages = citationPageIndices(statement.page_indices);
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
    pageIndices: statementPages,
    markdownStartLine: numberValue(statement.markdown_start_line) ?? null,
    markdownEndLine: numberValue(statement.markdown_end_line) ?? null,
    regions: statementRegions,
    snippet: null,
  };
}
