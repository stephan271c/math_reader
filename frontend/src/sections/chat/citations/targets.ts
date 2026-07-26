import type { DocumentStatementCatalogItem } from "@/lib/api/backend";
import {
  decodeLineRegions,
  decodePageIndices,
  decodePdfRegions,
  decodeRagSourcesData,
  decodeStatementSearchSourceDataPart,
} from "@/sections/chat/citations/contracts";
import type {
  RagSourceData,
  RagSourcesData,
  StatementSearchSourceData,
} from "@/lib/chat/types";
import {
  preferRegions,
  type DrawableHighlightRegion,
  type SourceHighlightRegion,
} from "@/lib/pdf/highlights";
import {
  statementNameIdentifierKinds,
  type StatementNameIdentifierKind,
} from "@/sections/chat/citations/statement-name-identifier.generated";

type CitationTargetBase = Readonly<{
  id: string;
  label: string;
  documentId: string;
  documentRef?: string;
  documentTitle?: string;
  pageIndices: readonly number[];
  markdownStartLine?: number | null;
  markdownEndLine?: number | null;
  regions: readonly DrawableHighlightRegion[];
  snippet?: string | null;
}>;

export type ChunkCitationTarget = CitationTargetBase &
  Readonly<{
    kind: "chunk";
    chunkId: string;
    sourceRef?: string;
  }>;

export type StatementNameIdentifier = Readonly<{
  kind: StatementNameIdentifierKind;
  normalizedLabel: string;
}>;

export type StatementCitationTarget = CitationTargetBase &
  Readonly<{
    kind: "statement";
    statementIndex: number;
    name?: string;
    statementType: string | null;
    authorLabel: string | null;
    systemNumber: string | null;
    identifiers?: readonly StatementNameIdentifier[];
    aliases: readonly string[];
  }>;

export type CitationTarget = ChunkCitationTarget | StatementCitationTarget;

export interface CitationHighlightTarget {
  documentId: string;
  label: string;
  regions: DrawableHighlightRegion[];
  pageIndices: number[];
}

type CitationLocationPayload = {
  pageIndices: number[];
  lineRegions: SourceHighlightRegion[];
  pdfRegions: DrawableHighlightRegion[];
};

type StatementCitationSource = {
  documentId: string;
  documentTitle?: string;
  statementIndex: number;
  name?: string;
  statementType: string | null;
  authorLabel: string | null;
  systemNumber: string | null;
  identifiers: readonly StatementNameIdentifier[];
  aliases: readonly string[];
  pageIndices: readonly number[];
  lineRegions: readonly SourceHighlightRegion[];
  pdfRegions: readonly DrawableHighlightRegion[];
  markdownStartLine: number | null;
  markdownEndLine: number | null;
  snippet: string | null;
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

function identifiersValue(value: unknown): StatementNameIdentifier[] {
  if (!Array.isArray(value)) return [];
  return value.flatMap((item) => {
    if (!isObject(item)) return [];
    const kind = statementNameIdentifierKinds.find(
      (candidate) => candidate === item.kind,
    );
    const normalizedLabel = stringValue(item.normalized_label);
    if (!kind || !normalizedLabel) return [];
    return [
      {
        kind,
        normalizedLabel,
      },
    ];
  });
}

export function uniqueCitationTargets<T extends CitationTarget>(
  targets: readonly T[],
): T[] {
  const seen = new Set<string>();
  const output: T[] = [];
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
): SourceHighlightRegion[] | null {
  return key in payload ? decodeLineRegions(payload[key]) : [];
}

function optionalPdfRegions(
  payload: Record<string, unknown>,
  key: string,
): DrawableHighlightRegion[] | null {
  return key in payload ? decodePdfRegions(payload[key]) : [];
}

function decodeRegionItems<T>(
  value: unknown,
  decodeArray: (value: unknown) => T[] | null,
): T[] {
  if (!Array.isArray(value)) {
    return [];
  }

  return value.flatMap((item) => decodeArray([item]) ?? []);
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
  };
}

function ragSourceTarget(payload: RagSourceData): ChunkCitationTarget | null {
  const chunkId = stringValue(payload.chunkId);
  if (!chunkId) return null;

  const regions = preferRegions({
    line_regions: payload.line_regions,
    pdf_regions: payload.pdf_regions,
  });
  const pageIndices = payload.pageIndices.length
    ? payload.pageIndices
    : uniquePageIndicesFromRegions([
        ...payload.line_regions,
        ...payload.pdf_regions,
      ]);
  if (!pageIndices.length && !regions.length) return null;
  return {
    id: payload.sourceId || payload.citationId,
    kind: "chunk",
    label: chunkId,
    documentId: payload.documentId,
    ...(payload.documentRef ? { documentRef: payload.documentRef } : {}),
    documentTitle: payload.documentTitle || payload.title,
    chunkId,
    ...(payload.sourceRef ? { sourceRef: payload.sourceRef } : {}),
    pageIndices,
    markdownStartLine: payload.markdownStartLine,
    markdownEndLine: payload.markdownEndLine,
    regions,
    snippet: payload.snippet,
  };
}

function statementCitationTarget(
  source: StatementCitationSource,
): StatementCitationTarget {
  const regions = preferRegions({
    line_regions: source.lineRegions,
    pdf_regions: source.pdfRegions,
  });
  const pageIndices = source.pageIndices.length
    ? source.pageIndices
    : uniquePageIndicesFromRegions([
        ...source.lineRegions,
        ...source.pdfRegions,
      ]);

  return {
    id: `${source.documentId}:statement:${source.statementIndex}`,
    kind: "statement",
    label: source.name ?? "Statement",
    documentId: source.documentId,
    documentTitle: source.documentTitle,
    statementIndex: source.statementIndex,
    name: source.name,
    statementType: source.statementType,
    authorLabel: source.authorLabel,
    systemNumber: source.systemNumber,
    ...(source.identifiers.length ? { identifiers: source.identifiers } : {}),
    aliases: source.aliases,
    pageIndices,
    markdownStartLine: source.markdownStartLine,
    markdownEndLine: source.markdownEndLine,
    regions,
    snippet: source.snippet,
  };
}

function statementCitationSourceFromCatalogPayload(
  statement: unknown,
): StatementCitationSource | null {
  if (!isObject(statement)) return null;

  const documentId = stringValue(statement.document_id);
  const statementIndex = numberValue(statement.statement_index);
  if (!documentId || statementIndex === undefined) return null;

  const location = citationLocation(statement, {
    pageIndices: "page_indices",
    lineRegions: "line_regions",
    pdfRegions: "pdf_regions",
  });
  if (!location) return null;

  return {
    documentId,
    statementIndex,
    documentTitle: stringValue(statement.document_title),
    name: stringValue(statement.name),
    statementType: stringValue(statement.statement_type) ?? null,
    authorLabel: stringValue(statement.author_label) ?? null,
    systemNumber: stringValue(statement.system_number) ?? null,
    identifiers: identifiersValue(statement.identifiers),
    aliases: aliasesValue(statement.aliases),
    pageIndices: location.pageIndices,
    lineRegions: location.lineRegions,
    pdfRegions: location.pdfRegions,
    markdownStartLine: numberValue(statement.markdown_start_line) ?? null,
    markdownEndLine: numberValue(statement.markdown_end_line) ?? null,
    snippet: snippetValue(statement.snippet),
  };
}

function statementCitationSourceFromDetail(
  statement: unknown,
): StatementCitationSource | null {
  if (!isObject(statement)) return null;

  const documentId = stringValue(statement.document_id);
  const statementIndex = numberValue(statement.statement_index);
  if (!documentId || statementIndex === undefined) return null;

  return {
    documentId,
    documentTitle: stringValue(statement.document_title),
    statementIndex,
    name: stringValue(statement.name),
    statementType: stringValue(statement.statement_type) ?? null,
    authorLabel: stringValue(statement.author_label) ?? null,
    systemNumber: stringValue(statement.system_number) ?? null,
    identifiers: identifiersValue(statement.identifiers),
    aliases: aliasesValue(statement.aliases),
    pageIndices: citationPageIndices(statement.page_indices),
    lineRegions: decodeRegionItems(statement.line_regions, decodeLineRegions),
    pdfRegions: decodeRegionItems(statement.pdf_regions, decodePdfRegions),
    markdownStartLine: numberValue(statement.markdown_start_line) ?? null,
    markdownEndLine: numberValue(statement.markdown_end_line) ?? null,
    snippet: null,
  };
}

function statementCitationSourceFromStatementSearchSource(
  source: StatementSearchSourceData,
): StatementCitationSource | null {
  const statementTarget = source.targets.find(
    (target) => target.kind === "statement",
  );
  if (!statementTarget) return null;

  return {
    documentId: source.document_id,
    documentTitle: stringValue(source.document_title),
    statementIndex: source.statement_index,
    name: stringValue(source.name),
    statementType: stringValue(source.statement_type) ?? null,
    authorLabel: stringValue(source.author_label) ?? null,
    systemNumber: stringValue(source.system_number) ?? null,
    identifiers: identifiersValue(source.identifiers),
    aliases: aliasesValue(source.aliases),
    pageIndices: statementTarget.page_indices,
    lineRegions: statementTarget.line_regions,
    pdfRegions: statementTarget.pdf_regions,
    markdownStartLine: null,
    markdownEndLine: null,
    snippet: null,
  };
}

export function citationTargetsFromMessageParts(
  parts: readonly unknown[],
): CitationTarget[] {
  const targets: CitationTarget[] = [];
  for (const part of parts) {
    const ragData = ragSourcesDataFromPart(part);
    if (ragData) {
      for (const source of ragData.sources) {
        const target = ragSourceTarget(source);
        if (target) targets.push(target);
      }
      continue;
    }

    const statementData = decodeStatementSearchSourceDataPart(part);
    if (statementData) {
      const source =
        statementCitationSourceFromStatementSearchSource(statementData);
      if (source) targets.push(statementCitationTarget(source));
    }
  }

  return uniqueCitationTargets(targets);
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

function uniquePageIndicesFromRegions(
  regions: readonly { page_index: number }[],
): number[] {
  const output: number[] = [];
  const seen = new Set<number>();
  for (const region of regions) {
    if (seen.has(region.page_index)) {
      continue;
    }
    seen.add(region.page_index);
    output.push(region.page_index);
  }
  return output;
}

export function pageIndicesForCitationTarget(
  target: CitationTarget,
): readonly number[] {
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
  payload: DocumentStatementCatalogItem[],
): StatementCitationTarget[];
export function citationTargetsFromStatementCatalog(
  payload: unknown,
): StatementCitationTarget[];
export function citationTargetsFromStatementCatalog(
  payload: unknown,
): StatementCitationTarget[] {
  if (!Array.isArray(payload)) return [];
  return uniqueCitationTargets(
    payload.flatMap((item) => {
      const source = statementCitationSourceFromCatalogPayload(item);
      return source ? [statementCitationTarget(source)] : [];
    }),
  );
}

export function citationTargetFromStatementDetail(
  statement: unknown,
): StatementCitationTarget {
  const source = statementCitationSourceFromDetail(statement);
  if (!source) {
    throw new Error("Invalid statement citation detail payload");
  }
  return statementCitationTarget(source);
}
