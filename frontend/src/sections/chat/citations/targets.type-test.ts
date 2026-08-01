import type {
  ChunkCitationTarget,
  CitationTarget,
  StatementCitationTarget,
} from "@/sections/chat/citations/targets";
import type {
  PublicStatementMentionResolution,
  PublicStatementSearchSourceIdentifier,
} from "@/lib/api-client/types.gen";
import type { StatementNameIdentifierKind } from "@/lib/chat/types";
import {
  statementMentionLabelNormalizationTiers,
  statementMentionMatchedLabelKinds,
  statementMentionResolutionMethods,
  statementMentionTieBreakers,
  statementMentionTypeMatchMethods,
  statementNameIdentifierKinds,
} from "@/sections/chat/citations/contracts";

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
  statementType: "Theorem",
  authorLabel: "4.5",
  systemNumber: "T4.5",
  aliases: ["Theorem 4.5"],
};

const targets: readonly CitationTarget[] = [chunkTarget, statementTarget];
const generatedIdentifierKind: PublicStatementSearchSourceIdentifier["kind"] =
  "author_label";
const localIdentifierKind: StatementNameIdentifierKind =
  generatedIdentifierKind;
type Equal<Left, Right> =
  (<Value>() => Value extends Left ? 1 : 2) extends <
    Value,
  >() => Value extends Right ? 1 : 2
    ? true
    : false;
const identifierKindTypesAreEqual: Equal<
  StatementNameIdentifierKind,
  PublicStatementSearchSourceIdentifier["kind"]
> = true;
const exhaustiveRuntimeIdentifierKinds: Record<
  PublicStatementSearchSourceIdentifier["kind"],
  PublicStatementSearchSourceIdentifier["kind"]
> = statementNameIdentifierKinds;
const exhaustiveResolutionMethods: Record<
  PublicStatementMentionResolution["method"],
  PublicStatementMentionResolution["method"]
> = statementMentionResolutionMethods;
const exhaustiveMatchedLabelKinds: Record<
  PublicStatementMentionResolution["matched_label_kind"],
  PublicStatementMentionResolution["matched_label_kind"]
> = statementMentionMatchedLabelKinds;
const exhaustiveLabelNormalizationTiers: Record<
  PublicStatementMentionResolution["label_normalization_tier"],
  PublicStatementMentionResolution["label_normalization_tier"]
> = statementMentionLabelNormalizationTiers;
const exhaustiveTypeMatchMethods: Record<
  NonNullable<PublicStatementMentionResolution["type_match_method"]>,
  NonNullable<PublicStatementMentionResolution["type_match_method"]>
> = statementMentionTypeMatchMethods;
const exhaustiveTieBreakers: Record<
  PublicStatementMentionResolution["tie_breaker"],
  PublicStatementMentionResolution["tie_breaker"]
> = statementMentionTieBreakers;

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
    statementType: null,
    authorLabel: null,
    systemNumber: null,
    aliases: [],
  };

  const chunkWithStatementMetadata: ChunkCitationTarget = {
    ...baseTarget,
    kind: "chunk",
    chunkId: "chunk_001",
    // @ts-expect-error statement metadata cannot be published on chunks.
    statementIndex: 4,
  };

  const statementWithChunkMetadata: StatementCitationTarget = {
    ...baseTarget,
    kind: "statement",
    statementIndex: 4,
    statementType: null,
    authorLabel: null,
    systemNumber: null,
    aliases: [],
    // @ts-expect-error chunk metadata cannot be published on statements.
    chunkId: "chunk_001",
  };

  void chunkWithoutChunkId;
  void statementWithoutStatementIndex;
  void chunkWithStatementMetadata;
  void statementWithChunkMetadata;
}

void targets;
void localIdentifierKind;
void identifierKindTypesAreEqual;
void exhaustiveRuntimeIdentifierKinds;
void exhaustiveResolutionMethods;
void exhaustiveMatchedLabelKinds;
void exhaustiveLabelNormalizationTiers;
void exhaustiveTypeMatchMethods;
void exhaustiveTieBreakers;

export {};
