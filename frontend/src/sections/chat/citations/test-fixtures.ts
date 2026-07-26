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
  documentRef?: string;
  sourceRef?: string;
  pageIndices?: number[];
  snippet?: string | null;
  markdownStartLine?: number | null;
  markdownEndLine?: number | null;
}): ChunkCitationTarget {
  return {
    id: `${options.documentId}:chunk:${options.chunkId}`,
    kind: "chunk",
    label: options.chunkId,
    documentId: options.documentId,
    ...(options.documentRef ? { documentRef: options.documentRef } : {}),
    documentTitle: options.documentTitle,
    chunkId: options.chunkId,
    ...(options.sourceRef ? { sourceRef: options.sourceRef } : {}),
    pageIndices: options.pageIndices ?? [],
    markdownStartLine: options.markdownStartLine ?? null,
    markdownEndLine: options.markdownEndLine ?? null,
    regions: [],
    snippet: options.snippet ?? null,
  };
}

export function statementCitationTarget(options: {
  documentId: string;
  statementIndex: number;
  name: string;
  documentTitle?: string;
  statementType?: string | null;
  authorLabel?: string | null;
  systemNumber?: string | null;
  aliases?: string[];
  pageIndices?: number[];
  snippet?: string | null;
}): StatementCitationTarget {
  return {
    id: `${options.documentId}:statement:${options.statementIndex}`,
    kind: "statement",
    label: options.name,
    documentId: options.documentId,
    documentTitle: options.documentTitle,
    statementIndex: options.statementIndex,
    name: options.name,
    statementType: options.statementType ?? null,
    authorLabel: options.authorLabel ?? null,
    systemNumber: options.systemNumber ?? null,
    identifiers: [],
    aliases: options.aliases ?? [],
    pageIndices: options.pageIndices ?? [],
    markdownStartLine: null,
    markdownEndLine: null,
    regions: [],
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
    markdownStartLine: 10,
    markdownEndLine: 12,
  }),
  statementCitationTarget({
    documentId: "doc-1",
    documentTitle: "Alpha Notes",
    statementIndex: 4,
    name: "Theorem 4.5",
    statementType: "Theorem",
    authorLabel: "4.5",
    systemNumber: "T4.5",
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

function ragSourceDataFromTarget(
  target: CitationTarget,
  index: number,
): RagSourceData | null {
  if (target.kind !== "chunk") return null;
  return {
    sourceId: target.id,
    sourceRef: target.sourceRef ?? target.chunkId,
    documentId: target.documentId,
    documentRef: target.documentRef ?? `D${index + 1}`,
    documentTitle: target.documentTitle ?? "",
    chunkId: target.chunkId,
    citationId: target.id,
    title: target.documentTitle ?? "",
    pageIndices: [...target.pageIndices],
    markdownStartLine: target.markdownStartLine ?? null,
    markdownEndLine: target.markdownEndLine ?? null,
    line_regions: [],
    pdf_regions: [],
    snippet: target.snippet ?? null,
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
          toolCallId: "call-rag",
          sources: targets.flatMap((target, index) => {
            const sourceData = ragSourceDataFromTarget(target, index);
            return sourceData ? [sourceData] : [];
          }),
        },
      },
      { type: "text", text: markdown, state: "done" },
    ],
  };
}
