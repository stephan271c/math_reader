export interface RegionGeometry {
  page_index: number;
  bbox_2d?: [number, number, number, number] | number[] | null;
}

export interface DocumentHighlightTarget {
  documentId: string;
  chunkId?: string;
  label: string;
  regions: RegionGeometry[];
}

interface ChunkLikePayload {
  chunk_id?: unknown;
  metadata?: {
    line_regions?: unknown;
    bbox_regions?: unknown;
  } | null;
}

function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

export function normalizeRegions(value: unknown): RegionGeometry[] {
  if (!Array.isArray(value)) {
    return [];
  }

  return value.flatMap((item) => {
    if (!item || typeof item !== "object") {
      return [];
    }

    const pageIndex = (item as { page_index?: unknown }).page_index;
    const bbox = (item as { bbox_2d?: unknown }).bbox_2d;
    if (!Number.isInteger(pageIndex) || !Array.isArray(bbox) || bbox.length !== 4) {
      return [];
    }

    const values = bbox.map((entry) =>
      typeof entry === "string" ? Number(entry) : entry,
    );
    if (!values.every(isFiniteNumber)) {
      return [];
    }

    return [
      {
        page_index: pageIndex as number,
        bbox_2d: values as [number, number, number, number],
      },
    ];
  });
}

export function preferRegions(metadata: {
  line_regions?: unknown;
  bbox_regions?: unknown;
} | null | undefined): RegionGeometry[] {
  if (!metadata) {
    return [];
  }

  const lineRegions = normalizeRegions(metadata.line_regions);
  if (lineRegions.length > 0) {
    return lineRegions;
  }
  return normalizeRegions(metadata.bbox_regions);
}

function buildChunkHighlightTarget(
  documentId: string,
  payload: ChunkLikePayload,
  fallbackLabel: string,
): DocumentHighlightTarget | null {
  const chunkId =
    typeof payload.chunk_id === "string" && payload.chunk_id.trim()
      ? payload.chunk_id
      : undefined;
  const regions = preferRegions(payload.metadata);
  if (!regions.length) {
    return null;
  }

  return {
    documentId,
    chunkId,
    label: chunkId ? `Highlight ${chunkId}` : fallbackLabel,
    regions,
  };
}

export function extractHighlightTargetsFromToolPayload(
  payload: unknown,
): DocumentHighlightTarget[] {
  if (Array.isArray(payload)) {
    return payload.flatMap((item) => extractHighlightTargetsFromToolPayload(item));
  }

  if (!payload || typeof payload !== "object") {
    return [];
  }

  const documentId = (payload as { document_id?: unknown }).document_id;
  if (typeof documentId !== "string" || !documentId.trim()) {
    return [];
  }

  const directTarget = buildChunkHighlightTarget(
    documentId,
    payload as ChunkLikePayload,
    "Highlight result",
  );
  if (directTarget) {
    return [directTarget];
  }

  const chunks = (payload as { chunks?: unknown }).chunks;
  if (!Array.isArray(chunks)) {
    return [];
  }

  return chunks.flatMap((chunk, index) => {
    if (!chunk || typeof chunk !== "object") {
      return [];
    }
    const target = buildChunkHighlightTarget(
      documentId,
      chunk as ChunkLikePayload,
      `Highlight result ${index + 1}`,
    );
    return target ? [target] : [];
  });
}
