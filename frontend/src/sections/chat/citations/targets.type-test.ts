import type {
  ChunkCitationTarget,
  CitationTarget,
  StatementCitationTarget,
} from "@/sections/chat/citations/targets";

const baseTarget = {
  id: "target-1",
  label: "Target",
  documentId: "doc-1",
  pageIndices: [],
  regions: [],
} as const;

const chunkTarget: ChunkCitationTarget = {
  ...baseTarget,
  kind: "chunk",
  chunkId: "chunk_001",
  sourceRef: "D1:chunk_001",
};

const statementTarget: StatementCitationTarget = {
  ...baseTarget,
  kind: "statement",
  statementIndex: 4,
};

const targets: readonly CitationTarget[] = [chunkTarget, statementTarget];

if (false) {
  // @ts-expect-error chunk targets require their chunk identity.
  const chunkWithoutChunkId: ChunkCitationTarget = {
    ...baseTarget,
    kind: "chunk",
  };

  // @ts-expect-error statement targets require their statement identity.
  const statementWithoutStatementIndex: StatementCitationTarget = {
    ...baseTarget,
    kind: "statement",
  };

  const chunkWithStatementMetadata: ChunkCitationTarget = {
    ...baseTarget,
    kind: "chunk",
    chunkId: "chunk_001",
    // @ts-expect-error statement identity cannot be published on chunks.
    statementIndex: 4,
  };

  const statementWithChunkMetadata: StatementCitationTarget = {
    ...baseTarget,
    kind: "statement",
    statementIndex: 4,
    // @ts-expect-error chunk identity cannot be published on statements.
    chunkId: "chunk_001",
  };

  void chunkWithoutChunkId;
  void statementWithoutStatementIndex;
  void chunkWithStatementMetadata;
  void statementWithChunkMetadata;
}

void targets;

export {};
