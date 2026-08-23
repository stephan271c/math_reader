import type {
  AssistantChatMessage,
  RagSourceData,
  StatementSearchSourceData,
} from "@/lib/chat/types";
import type { DocumentStatementCitationTargetRead } from "@/lib/api-client/types.gen";
import type { DrawableHighlightRegion } from "@/lib/pdf/highlights";

type CitationTargetBase = Readonly<{
  id: string;
  label: string;
  documentId: string;
  documentTitle?: string;
  pageIndices: readonly number[];
  regions: readonly DrawableHighlightRegion[];
  snippet?: string | null;
}>;

export type ChunkCitationCompanionTarget = Readonly<{
  statementIndex: number;
  name: string;
  partKind: "statement" | "proof";
  pageIndices: readonly number[];
  regions: readonly DrawableHighlightRegion[];
}>;

export type ChunkCitationTarget = CitationTargetBase &
  Readonly<{
    kind: "chunk";
    chunkId: string;
    sourceRef?: string;
    companionTargets?: readonly ChunkCitationCompanionTarget[];
  }>;

export type StatementCitationTarget = CitationTargetBase &
  Readonly<{
    kind: "statement";
    statementIndex: number;
    name?: string;
  }>;

export type CitationTarget = ChunkCitationTarget | StatementCitationTarget;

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
    ...targetGeometry(source.regions),
    snippet: null,
  };
}

export function citationTargetsFromMessageParts(
  parts: AssistantChatMessage["parts"],
): CitationTarget[] {
  const targets: CitationTarget[] = [];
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
    }
  }

  return uniqueCitationTargets(targets);
}

export function pageIndicesForCitationTarget(
  target: CitationTarget,
): readonly number[] {
  return uniquePageIndicesFromRegions(target.regions);
}

export function highlightsFromSearchSource(
  source: StatementSearchSourceData,
): CitationHighlightTarget[] {
  const geometry = targetGeometry(source.regions);
  if (!geometry.regions.length && !geometry.pageIndices.length) return [];
  return [
    {
      documentId: source.documentId,
      label: source.name ? `Highlight ${source.name}` : "Highlight statement",
      ...geometry,
    },
  ];
}

export function citationTargetFromStatementMention(options: {
  documentId: string;
  statementIndex: number;
  statementName: string;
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
    snippet: null,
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
