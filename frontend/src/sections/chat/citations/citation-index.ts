import {
  uniqueCitationTargets,
  type ChunkCitationTarget,
  type CitationTarget,
} from "@/sections/chat/citations/targets";
import {
  documentDisplayLabels,
  type DocumentDisplayLabel,
} from "@/sections/chat/citations/labels";

export class CitationIndex {
  readonly targets: CitationTarget[];
  readonly targetIndexes: Map<string, number>;
  readonly targetsById: Map<string, CitationTarget>;
  readonly chunkTargets: ChunkCitationTarget[];
  readonly targetsBySourceRef: Map<string, CitationTarget[]>;
  readonly chunkTargetsByChunkId: Map<string, ChunkCitationTarget[]>;
  readonly documentLabels: Map<string, DocumentDisplayLabel>;

  constructor(targets: readonly CitationTarget[]) {
    this.targets = uniqueCitationTargets(targets);
    this.targetIndexes = new Map(
      this.targets.map((target, index) => [target.id, index] as const),
    );
    this.targetsById = new Map(
      this.targets.map((target) => [target.id, target] as const),
    );
    this.chunkTargets = this.targets.filter(
      (target): target is ChunkCitationTarget => target.kind === "chunk",
    );
    this.targetsBySourceRef = new Map();
    this.chunkTargetsByChunkId = new Map();
    for (const target of this.chunkTargets) {
      const existing = this.chunkTargetsByChunkId.get(target.chunkId) ?? [];
      existing.push(target);
      this.chunkTargetsByChunkId.set(target.chunkId, existing);
    }
    for (const target of this.targets) {
      const sourceRef =
        target.kind === "chunk"
          ? target.sourceRef
          : target.kind === "statement"
            ? target.sourceRef
            : target.kind === "external-source"
              ? target.sourceRef
              : undefined;
      if (!sourceRef) continue;
      const existing = this.targetsBySourceRef.get(sourceRef) ?? [];
      existing.push(target);
      this.targetsBySourceRef.set(sourceRef, existing);
    }
    this.documentLabels = documentDisplayLabels(this.targets);
  }

  targetIndex(targetId: string): number | undefined {
    return this.targetIndexes.get(targetId);
  }

  targetById(targetId: string): CitationTarget | undefined {
    return this.targetsById.get(targetId);
  }

  fallbackNumber(target: CitationTarget, defaultNumber: number): number {
    const index = this.targetIndex(target.id);
    return index === undefined ? defaultNumber : index + 1;
  }

  resolveSourceRef(rawId: string): CitationTarget | null {
    const targetById = this.targetById(rawId);
    return (
      (targetById?.kind === "external-source" ? null : targetById) ??
      this.uniqueSourceRefTarget(rawId) ??
      this.uniqueChunkTarget(rawId) ??
      null
    );
  }

  uniqueSourceRefTarget(sourceRef: string | null): CitationTarget | null {
    if (!sourceRef) return null;
    const matches = this.targetsBySourceRef.get(sourceRef) ?? [];
    return matches.length === 1 ? matches[0] : null;
  }

  uniqueChunkTarget(chunkId: string | null): ChunkCitationTarget | null {
    if (!chunkId) return null;
    const matches = this.chunkTargetsByChunkId.get(chunkId) ?? [];
    return matches.length === 1 ? matches[0] : null;
  }
}

export function mergeCitationTargets(
  ...targetGroups: ReadonlyArray<readonly CitationTarget[]>
): CitationTarget[] {
  return uniqueCitationTargets(targetGroups.flat());
}
