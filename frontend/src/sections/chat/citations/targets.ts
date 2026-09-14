import {
  isCitableExternalSource,
  type CitableExternalSource,
} from "./external-sources";
import type {
  AssistantChatMessage,
  CitationExclusionsData,
  ExternalSourceArtifactEntryData,
  RagSourceData,
  ReadFileCitationSourceData,
  StatementSearchSourceData,
} from "@/lib/chat/types";
import type { DocumentStatementCitationTargetRead } from "@/lib/api-client/types.gen";
import type { DrawableHighlightRegion } from "@/lib/pdf/highlights";

type CitationTargetBase = Readonly<{
  id: string;
  label: string;
  snippet?: string | null;
}>;

type DocumentCitationTargetBase = CitationTargetBase &
  Readonly<{
    documentId: string;
    documentTitle?: string;
    pageIndices: readonly number[];
    regions: readonly DrawableHighlightRegion[];
  }>;

export type ChunkCitationCompanionTarget = Readonly<{
  statementIndex: number;
  name: string;
  partKind: "statement" | "proof";
  pageIndices: readonly number[];
  regions: readonly DrawableHighlightRegion[];
}>;

export type ChunkCitationTarget = DocumentCitationTargetBase &
  Readonly<{
    kind: "chunk";
    chunkId: string;
    sourceRef?: string;
    companionTargets?: readonly ChunkCitationCompanionTarget[];
  }>;

export type StatementCitationTarget = DocumentCitationTargetBase &
  Readonly<{
    kind: "statement";
    statementIndex: number;
    name?: string;
    sourceRef?: string;
  }>;

export type ReadCitationTarget = DocumentCitationTargetBase &
  Readonly<{
    kind: "read";
    startLine: number;
    endLine: number;
  }>;

export type ExternalSourceCitationTarget = CitationTargetBase &
  Readonly<{
    kind: "external-source";
    sourceRef: string;
    entry: ExternalSourceArtifactEntryData & {
      source: CitableExternalSource;
      sourceRef: string;
    };
    documentId?: never;
    documentTitle?: never;
    pageIndices?: never;
    regions?: never;
  }>;

export type CitationTarget =
  | ChunkCitationTarget
  | ReadCitationTarget
  | StatementCitationTarget
  | ExternalSourceCitationTarget;

export interface CitationHighlightTarget {
  documentId: string;
  label: string;
  regions: DrawableHighlightRegion[];
  pageIndices: number[];
}

export type CitationHighlightGeometry = Readonly<{
  pageIndices: number[];
  regions: DrawableHighlightRegion[];
}>;

export function stringValue(value: unknown): string | undefined {
  return typeof value === "string" && value.trim() ? value.trim() : undefined;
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

function uniquePageIndicesFromRegions(
  regions: readonly { page_index: number }[],
): number[] {
  const output: number[] = [];
  const seen = new Set<number>();
  for (const region of regions) {
    if (seen.has(region.page_index)) continue;
    seen.add(region.page_index);
    output.push(region.page_index);
  }
  return output;
}

function targetGeometry(
  sourceRegions: readonly {
    page_index: number;
    rect: { x0: number; y0: number; x1: number; y1: number };
  }[],
): {
  pageIndices: number[];
  regions: DrawableHighlightRegion[];
} {
  const regions = sourceRegions.map(({ page_index, rect }) => ({
    page_index,
    bbox_2d: [rect.x0, rect.y0, rect.x1, rect.y1] as [
      number,
      number,
      number,
      number,
    ],
  }));
  return {
    pageIndices: uniquePageIndicesFromRegions(regions),
    regions,
  };
}

function uniquePageIndices(pageIndices: readonly number[]): number[] {
  return [...new Set(pageIndices)];
}

export function highlightGeometryForCitationTarget(
  target: CitationTarget,
): CitationHighlightGeometry {
  if (target.kind === "external-source") {
    return { pageIndices: [], regions: [] };
  }
  if (target.kind !== "chunk" || !target.companionTargets?.length) {
    return {
      pageIndices: [...target.pageIndices],
      regions: [...target.regions],
    };
  }
  return {
    pageIndices: uniquePageIndices([
      ...target.pageIndices,
      ...target.companionTargets.flatMap((companion) => companion.pageIndices),
    ]),
    regions: [
      ...target.regions,
      ...target.companionTargets.flatMap((companion) => companion.regions),
    ],
  };
}

export function citationTargetFromRagSource(
  payload: RagSourceData,
): ChunkCitationTarget | null {
  const geometry = targetGeometry(payload.regions);
  if (!geometry.pageIndices.length && !geometry.regions.length) return null;
  const companionTargets = payload.companions.flatMap((companion) => {
    const companionGeometry = targetGeometry(companion.regions);
    return companionGeometry.pageIndices.length ||
      companionGeometry.regions.length
      ? [
          {
            statementIndex: companion.statementIndex,
            name: companion.name,
            partKind: companion.partKind,
            ...companionGeometry,
          },
        ]
      : [];
  });
  return {
    id: payload.citationId,
    kind: "chunk",
    label: payload.chunkId,
    documentId: payload.documentId,
    documentTitle: payload.title,
    chunkId: payload.chunkId,
    sourceRef: payload.sourceRef,
    ...(companionTargets.length ? { companionTargets } : {}),
    ...geometry,
    snippet: payload.snippet,
  };
}

export function citationTargetFromStatementSearchSource(
  source: StatementSearchSourceData,
): StatementCitationTarget {
  return {
    id: source.citationId,
    kind: "statement",
    label: source.name || "Statement",
    documentId: source.documentId,
    documentTitle: source.title,
    statementIndex: source.statementIndex,
    name: stringValue(source.name),
    sourceRef: source.sourceRef,
    ...targetGeometry(source.regions),
    snippet: source.snippet ?? null,
  };
}

export function citationTargetFromReadFileSource(
  source: ReadFileCitationSourceData,
  preview: string,
): ReadCitationTarget {
  return {
    id: source.citationId,
    kind: "read",
    label: `Lines ${source.startLine}–${source.endLine}`,
    documentId: source.documentId,
    documentTitle: source.title,
    startLine: source.startLine,
    endLine: source.endLine,
    ...targetGeometry(source.regions),
    // Older messages only saved the short tool preview, sometimes with gutters.
    snippet: source.snippet ?? preview.replace(/^\d{5,} \| ?/gm, ""),
  };
}

export function citationTargetsFromMessageParts(
  parts: AssistantChatMessage["parts"],
  messageId = "assistant",
): CitationTarget[] {
  const targets: CitationTarget[] = [];
  const externalSourceRefCounts = new Map<string, number>();
  for (const part of parts) {
    if (part.type === "data-rag-sources") {
      for (const source of part.data.sources) {
        const target = citationTargetFromRagSource(source);
        if (target) targets.push(target);
      }
      continue;
    }

    if (part.type === "data-statement-search-source") {
      targets.push(citationTargetFromStatementSearchSource(part.data));
      continue;
    }

    if (part.type === "data-read-file-result" && part.data.source) {
      targets.push(
        citationTargetFromReadFileSource(part.data.source, part.data.preview),
      );
      continue;
    }

    if (part.type === "data-external-source-tool-result") {
      for (const entry of part.data.entries) {
        if (
          !isCitableExternalSource(entry.source) ||
          entry.sourceRef === undefined
        ) {
          continue;
        }
        targets.push({
          id: `${messageId}:external-source:${entry.sourceRef}`,
          kind: "external-source",
          label: entry.section
            ? `${entry.title}: ${entry.section}`
            : entry.title,
          sourceRef: entry.sourceRef,
          entry: {
            ...entry,
            source: entry.source,
            sourceRef: entry.sourceRef,
          },
          snippet: entry.content,
        });
        externalSourceRefCounts.set(
          entry.sourceRef,
          (externalSourceRefCounts.get(entry.sourceRef) ?? 0) + 1,
        );
      }
    }
  }

  // CitationIndex retains every alias while deduplicating canonical targets.
  return targets.filter(
    (target) =>
      target.kind !== "external-source" ||
      externalSourceRefCounts.get(target.sourceRef) === 1,
  );
}

export function citationExclusionsFromMessageParts(
  parts: AssistantChatMessage["parts"],
): CitationExclusionsData {
  const exclusions = parts.filter(
    (part) => part.type === "data-citation-exclusions",
  );
  return {
    canonicalIds: exclusions.flatMap((part) => part.data.canonicalIds),
    aliases: exclusions.flatMap((part) => part.data.aliases),
  };
}

export function pageIndicesForCitationTarget(
  target: CitationTarget,
): readonly number[] {
  if (target.kind === "external-source") return [];
  return uniquePageIndicesFromRegions(target.regions);
}

export function citationTargetFromStatementMention(options: {
  documentId: string;
  statementIndex: number;
  statementName: string;
  snippet?: string | null;
}): StatementCitationTarget {
  return {
    id: `${options.documentId}:statement:${options.statementIndex}`,
    kind: "statement",
    label: options.statementName,
    documentId: options.documentId,
    statementIndex: options.statementIndex,
    name: options.statementName,
    pageIndices: [],
    regions: [],
    snippet: options.snippet ?? null,
  };
}

export function citationTargetFromStatementCitationTarget(
  payload: DocumentStatementCitationTargetRead,
): StatementCitationTarget {
  const {
    document_id: documentId,
    statement_index: statementIndex,
    name,
    regions,
  } = payload;

  return {
    id: `${documentId}:statement:${statementIndex}`,
    kind: "statement",
    label: name,
    documentId,
    statementIndex,
    name,
    ...targetGeometry(regions),
    snippet: null,
  };
}
