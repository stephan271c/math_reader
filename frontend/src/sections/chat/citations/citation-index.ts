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
  readonly targetsBySourceRef: Map<string, ChunkCitationTarget[]>;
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
      if (target.sourceRef) {
        const existing = this.targetsBySourceRef.get(target.sourceRef) ?? [];
        existing.push(target);
        this.targetsBySourceRef.set(target.sourceRef, existing);
      }
      const existing = this.chunkTargetsByChunkId.get(target.chunkId) ?? [];
      existing.push(target);
      this.chunkTargetsByChunkId.set(target.chunkId, existing);
    }
    this.documentLabels = documentDisplayLabels(this.targets);
  }

  targetIndex(targetId: string): number | undefined {
    return this.targetIndexes.get(targetId);
  }

  targetById(targetId: string): CitationTarget | undefined {
    return this.targetsById.get(targetId);
  }

  fallbackIndex(target: CitationTarget, defaultIndex: number): number {
    const index = this.targetIndex(target.id);
    return index === undefined ? defaultIndex : index + 1;
  }

  resolveSourceRef(rawId: string): CitationTarget | null {
    return (
      this.targetById(rawId) ??
      this.uniqueSourceRefTarget(rawId) ??
      this.uniqueChunkTarget(rawId) ??
      null
    );
  }

  uniqueSourceRefTarget(sourceRef: string | null): ChunkCitationTarget | null {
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
