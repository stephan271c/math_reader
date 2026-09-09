import type { CitationIndex } from "@/sections/chat/citations/citation-index";
import type {
  ChunkCitationTarget,
  CitationTarget,
} from "@/sections/chat/citations/targets";

export type FallbackSourceRow = {
  label: "Sources" | "Other sources";
  targets: ChunkCitationTarget[];
};

export type SourceRowCitationButton = {
  target: ChunkCitationTarget;
  label: string;
  title: string;
};

export type RenderSourceRow = {
  label: FallbackSourceRow["label"];
  buttons: SourceRowCitationButton[];
};

export type DocumentDisplayLabel = {
  label: string;
  ordinal: string;
  title?: string;
  hasDuplicateTitle: boolean;
};

export function documentDisplayLabels(
  targets: readonly CitationTarget[],
): Map<string, DocumentDisplayLabel> {
  const titlesByDocument = new Map<string, string | undefined>();
  const ordinalsByDocument = new Map<string, string>();

  for (const target of targets) {
    if (target.kind === "external-source") continue;
    const title = target.documentTitle?.trim() || undefined;
    if (!ordinalsByDocument.has(target.documentId)) {
      ordinalsByDocument.set(
        target.documentId,
        `D${ordinalsByDocument.size + 1}`,
      );
      titlesByDocument.set(target.documentId, title);
    } else if (title && !titlesByDocument.get(target.documentId)) {
      titlesByDocument.set(target.documentId, title);
    }
  }

  const titleCounts = new Map<string, number>();
  for (const title of titlesByDocument.values()) {
    if (!title) continue;
    titleCounts.set(title, (titleCounts.get(title) ?? 0) + 1);
  }

  const labels = new Map<string, DocumentDisplayLabel>();
  for (const [documentId, ordinal] of ordinalsByDocument) {
    const title = titlesByDocument.get(documentId);
    const hasDuplicateTitle = !!title && (titleCounts.get(title) ?? 0) > 1;
    labels.set(documentId, {
      label: title
        ? hasDuplicateTitle
          ? `${title} (${ordinal})`
          : title
        : ordinal,
      ordinal,
      title,
      hasDuplicateTitle,
    });
  }
  return labels;
}

export function sourceRowTargetLabel(
  target: ChunkCitationTarget,
  fallbackNumber: number,
): string {
  const canonicalChunkNumber = target.chunkId.match(/^chunk_(\d+)$/)?.[1];
  if (canonicalChunkNumber) {
    return canonicalChunkNumber.replace(/^0+/, "") || "0";
  }

  const label = target.label.trim();
  return label || String(fallbackNumber);
}

function chunkSourceDescriptor(
  target: ChunkCitationTarget,
  fallbackNumber: number,
): string {
  const label = sourceRowTargetLabel(target, fallbackNumber);
  return /^\d+$/.test(label) ? `chunk ${label}` : label;
}

function sourceTokenLabelWithDocumentLabel(
  target: CitationTarget,
  fallbackNumber: number,
  documentLabel?: DocumentDisplayLabel,
): string {
  switch (target.kind) {
    case "statement": {
      const displayLabel =
        documentLabel?.label ??
        target.documentTitle?.trim() ??
        target.documentId;
      return `${displayLabel}: ${target.name ?? target.label}`;
    }
    case "chunk": {
      const displayLabel =
        documentLabel?.label ??
        target.documentTitle?.trim() ??
        target.documentId;
      const descriptor = chunkSourceDescriptor(target, fallbackNumber);
      if (documentLabel?.title && documentLabel.hasDuplicateTitle) {
        return `${documentLabel.title} (${documentLabel.ordinal}, ${descriptor})`;
      }
      return `${displayLabel} (${descriptor})`;
    }
    case "read": {
      const displayLabel =
        documentLabel?.label ??
        target.documentTitle?.trim() ??
        target.documentId;
      return `${displayLabel}: lines ${target.startLine}–${target.endLine}`;
    }
    case "external-source":
      return target.entry.section
        ? `${target.entry.title}: ${target.entry.section}`
        : target.entry.title;
  }
}

function escapedMarkdownLinkLabel(label: string): string {
  return label.replace(/([\\[\]])/g, "\\$1");
}

export function sourceTokenMarkdown(
  target: CitationTarget,
  index: number,
  documentLabels: Map<string, DocumentDisplayLabel>,
): string {
  const label = escapedMarkdownLinkLabel(
    sourceTokenLabelWithDocumentLabel(
      target,
      index + 1,
      target.kind === "external-source"
        ? undefined
        : documentLabels.get(target.documentId),
    ),
  );
  return `[${label}](citation:${encodeURIComponent(target.id)})`;
}

export function sourceRowTargetLabels(
  targets: readonly ChunkCitationTarget[],
  fallbackNumberForTarget: (
    target: ChunkCitationTarget,
    index: number,
  ) => number,
): string[] {
  const baseLabels = targets.map((target, index) =>
    sourceRowTargetLabel(target, fallbackNumberForTarget(target, index)),
  );
  const labelCounts = new Map<string, number>();
  for (const label of baseLabels) {
    labelCounts.set(label, (labelCounts.get(label) ?? 0) + 1);
  }

  const documentLabels = documentDisplayLabels(targets);

  return baseLabels.map((label, index) =>
    (labelCounts.get(label) ?? 0) > 1
      ? `${
          documentLabels.get(targets[index].documentId)?.label ??
          targets[index].documentId
        }:${label}`
      : label,
  );
}

export function fallbackSourceRow(
  targets: readonly CitationTarget[],
  annotation: { explicitChunkTargetIds: readonly string[] },
): FallbackSourceRow | null {
  const chunkTargets = targets.filter(
    (target): target is ChunkCitationTarget => target.kind === "chunk",
  );
  if (!chunkTargets.length) return null;

  const explicitTargetIds = new Set(annotation.explicitChunkTargetIds);
  if (!explicitTargetIds.size) {
    return { label: "Sources", targets: chunkTargets };
  }

  const remainingTargets = chunkTargets.filter(
    (target) => !explicitTargetIds.has(target.id),
  );
  return remainingTargets.length
    ? { label: "Other sources", targets: remainingTargets }
    : null;
}

export function renderSourceRow(
  sourceRow: FallbackSourceRow,
  citationIndex: CitationIndex,
): RenderSourceRow {
  const fallbackNumbers = sourceRow.targets.map((target, index) =>
    citationIndex.fallbackNumber(target, index + 1),
  );
  const labels = sourceRowTargetLabels(
    sourceRow.targets,
    (_target, index) => fallbackNumbers[index] ?? index + 1,
  );

  return {
    label: sourceRow.label,
    buttons: sourceRow.targets.map((target, index) => {
      const label = labels[index] ?? String(index + 1);
      const baseLabel = sourceRowTargetLabel(
        target,
        fallbackNumbers[index] ?? index + 1,
      );
      const title = target.snippet ?? target.label;
      return {
        target,
        label,
        title:
          label !== baseLabel
            ? `${target.documentTitle ?? target.documentId} - ${title}`
            : title,
      };
    }),
  };
}
