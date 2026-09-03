import type {
  ChunkCitationTarget,
  CitationTarget,
  StatementCitationTarget,
} from "@/sections/chat/citations/targets";
import type { AssistantChatMessage, RagSourceData } from "@/lib/chat/types";

export function chunkCitationTarget(options: {
  documentId: string;
  chunkId: string;
  documentTitle?: string;
  sourceRef?: string;
  pageIndices?: number[];
  snippet?: string | null;
}): ChunkCitationTarget {
  const pageIndices = options.pageIndices ?? [];
  return {
    id: `${options.documentId}:chunk:${options.chunkId}`,
    kind: "chunk",
    label: options.chunkId,
    documentId: options.documentId,
    documentTitle: options.documentTitle,
    chunkId: options.chunkId,
    ...(options.sourceRef ? { sourceRef: options.sourceRef } : {}),
    pageIndices,
    regions: pageIndices.map((page_index) => ({
      page_index,
      bbox_2d: [1, 2, 3, 4] as [number, number, number, number],
    })),
    snippet: options.snippet ?? null,
  };
}

export function statementCitationTarget(options: {
  documentId: string;
  statementIndex: number;
  name: string;
  documentTitle?: string;
  sourceRef?: string;
  pageIndices?: number[];
  snippet?: string | null;
}): StatementCitationTarget {
  const pageIndices = options.pageIndices ?? [];
  return {
    id: `${options.documentId}:statement:${options.statementIndex}`,
    kind: "statement",
    label: options.name,
    documentId: options.documentId,
    documentTitle: options.documentTitle,
    statementIndex: options.statementIndex,
    name: options.name,
    ...(options.sourceRef ? { sourceRef: options.sourceRef } : {}),
    pageIndices,
    regions: pageIndices.map((page_index) => ({
      page_index,
      bbox_2d: [1, 2, 3, 4] as [number, number, number, number],
    })),
    snippet: options.snippet ?? null,
  };
}

export const retrievalTargets: CitationTarget[] = [
  chunkCitationTarget({
    documentId: "doc-1",
    documentTitle: "Alpha Notes",
    chunkId: "chunk_001",
    pageIndices: [0],
    snippet: "Chunk one text",
  }),
  statementCitationTarget({
    documentId: "doc-1",
    documentTitle: "Alpha Notes",
    statementIndex: 4,
    name: "Theorem 4.5",
    pageIndices: [0],
    snippet: "Theorem statement.",
  }),
];

export const multiChunkTargets: CitationTarget[] = [
  chunkCitationTarget({
    documentId: "doc-1",
    documentTitle: "Alpha Notes",
    chunkId: "chunk_001",
    pageIndices: [0],
    snippet: "Chunk one text",
  }),
  chunkCitationTarget({
    documentId: "doc-1",
    documentTitle: "Alpha Notes",
    chunkId: "chunk_002",
    pageIndices: [1],
    snippet: "Chunk two text",
  }),
  chunkCitationTarget({
    documentId: "doc-1",
    documentTitle: "Alpha Notes",
    chunkId: "chunk_003",
    pageIndices: [2],
    snippet: "Chunk three text",
  }),
];

function ragSourceDataFromTarget(target: CitationTarget): RagSourceData | null {
  if (target.kind !== "chunk") return null;
  return {
    citationId: target.id,
    sourceRef: target.sourceRef ?? target.chunkId,
    documentId: target.documentId,
    title: target.documentTitle ?? "",
    chunkId: target.chunkId,
    regions: target.regions.map(({ page_index, bbox_2d }) => ({
      page_index,
      rect: {
        x0: bbox_2d[0],
        y0: bbox_2d[1],
        x1: bbox_2d[2],
        y1: bbox_2d[3],
      },
    })),
    snippet: target.snippet ?? null,
    companions: [],
  };
}

export function messageWithRagSources(
  markdown: string,
  targets: readonly CitationTarget[],
): AssistantChatMessage {
  return {
    id: "assistant-1",
    role: "assistant",
    metadata: {},
    parts: [
      {
        type: "data-rag-sources",
        id: "call-rag",
        data: {
          sources: targets.flatMap((target) => {
            const sourceData = ragSourceDataFromTarget(target);
            return sourceData ? [sourceData] : [];
          }),
        },
      },
      { type: "text", text: markdown, state: "done" },
    ],
  };
}
