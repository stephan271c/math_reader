export type HighlightBBox = [number, number, number, number];

export interface SourceHighlightRegion {
  page_index: number;
  bbox_2d?: HighlightBBox | null;
  global_line_index?: number | null;
  block_index?: number | null;
  line_index?: number | null;
}

export type RegionGeometry = SourceHighlightRegion;

export interface DrawableHighlightRegion {
  page_index: number;
  bbox_2d: HighlightBBox;
}

export interface DocumentHighlightTarget {
  documentId: string;
  chunkId?: string;
  label: string;
  regions: DrawableHighlightRegion[];
}

export interface HighlightRect {
  origin: {
    x: number;
    y: number;
  };
  size: {
    width: number;
    height: number;
  };
}

export interface HighlightScrollTarget {
  pageIndex: number;
  pageCoordinates: {
    x: number;
    y: number;
  };
}

interface ChunkLikePayload {
  chunk_id?: unknown;
  line_regions?: unknown;
  pdf_regions?: unknown;
}

function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function isDrawableBBox(value: unknown[]): value is HighlightBBox {
  if (!value.every(isFiniteNumber)) {
    return false;
  }
  const [x0, y0, x1, y1] = value;
  return x0 < x1 && y0 < y1;
}

export function normalizeRegions(value: unknown): DrawableHighlightRegion[] {
  if (!Array.isArray(value)) {
    return [];
  }

  return value.flatMap((item) => {
    if (!item || typeof item !== "object") {
      return [];
    }

    const pageIndex = (item as { page_index?: unknown }).page_index;
    const bbox = (item as { bbox_2d?: unknown }).bbox_2d;
    if (
      typeof pageIndex !== "number" ||
      !Number.isInteger(pageIndex) ||
      pageIndex < 0 ||
      !Array.isArray(bbox) ||
      bbox.length !== 4
    ) {
      return [];
    }

    const values = bbox.map((entry) =>
      typeof entry === "string" ? Number(entry) : entry,
    );
    if (!isDrawableBBox(values)) {
      return [];
    }

    return [
      {
        page_index: pageIndex,
        bbox_2d: values,
      },
    ];
  });
}

function drawableRegionsFromSourceRegions(
  regions: readonly SourceHighlightRegion[] | null | undefined,
): DrawableHighlightRegion[] {
  return (regions ?? []).flatMap((region) => {
    if (!region.bbox_2d) {
      return [];
    }
    return [
      {
        page_index: region.page_index,
        bbox_2d: region.bbox_2d,
      },
    ];
  });
}

export function preferRegions(payload: {
  line_regions?: readonly SourceHighlightRegion[] | null;
  pdf_regions?: readonly DrawableHighlightRegion[] | null;
}): DrawableHighlightRegion[] {
  const lineRegions = drawableRegionsFromSourceRegions(payload.line_regions);
  if (lineRegions.length > 0) {
    return lineRegions;
  }
  return [...(payload.pdf_regions ?? [])];
}

function preferRawRegions(payload: {
  line_regions?: unknown;
  pdf_regions?: unknown;
}): DrawableHighlightRegion[] {
  const lineRegions = normalizeRegions(payload.line_regions);
  if (lineRegions.length > 0) {
    return lineRegions;
  }
  return normalizeRegions(payload.pdf_regions);
}

export function regionToHighlightRect(
  region: DrawableHighlightRegion,
): HighlightRect {
  const [x0, y0, x1, y1] = region.bbox_2d;
  return {
    origin: { x: x0, y: y0 },
    size: { width: x1 - x0, height: y1 - y0 },
  };
}

export function unionHighlightRects(
  rects: [HighlightRect, ...HighlightRect[]],
): HighlightRect;
export function unionHighlightRects(
  rects: HighlightRect[],
): HighlightRect | null;
export function unionHighlightRects(
  rects: HighlightRect[],
): HighlightRect | null {
  if (!rects.length) {
    return null;
  }
  const left = Math.min(...rects.map((rect) => rect.origin.x));
  const top = Math.min(...rects.map((rect) => rect.origin.y));
  const right = Math.max(
    ...rects.map((rect) => rect.origin.x + rect.size.width),
  );
  const bottom = Math.max(
    ...rects.map((rect) => rect.origin.y + rect.size.height),
  );
  return {
    origin: { x: left, y: top },
    size: { width: right - left, height: bottom - top },
  };
}

export function highlightScrollTargetFromRegions(
  regions: DrawableHighlightRegion[],
): HighlightScrollTarget | null {
  const firstRegion = regions[0];
  if (!firstRegion) {
    return null;
  }

  const rects: [HighlightRect, ...HighlightRect[]] = [
    regionToHighlightRect(firstRegion),
    ...regions
      .slice(1)
      .filter((region) => region.page_index === firstRegion.page_index)
      .map(regionToHighlightRect),
  ];
  const rect = unionHighlightRects(rects);

  return {
    pageIndex: firstRegion.page_index,
    pageCoordinates: {
      x: rect.origin.x + rect.size.width / 2,
      y: rect.origin.y,
    },
  };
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
  const regions = preferRawRegions(payload);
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
    return payload.flatMap((item) =>
      extractHighlightTargetsFromToolPayload(item),
    );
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
